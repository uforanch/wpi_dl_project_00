"""
Temporal VideoMAE version of the cross-modal masked autoencoder (--model videomae_t).

videomae_ae.VideoMAEAE feeds VideoMAE a single frame repeated twice, so the
video model never sees anything change over time. This model gives the EVENT
encoder real time instead: the event voxel grid already splits its time window
into bins, so those bins become the frames of a short video clip.

    event voxel grid (5 bins) -> 1x1 conv -> clip of T frames x 3 ch -> VideoMAE (T frames)
        tokens: (T/2) time steps x 16x16 patches  -> stacked per patch -> 1x1 proj -> 256 ch
    thermal frame -> 3 ch -> repeated 2-frame clip -> VideoMAE (as in videomae)  -> 1x1 proj -> 256 ch
    -> fusion bottleneck (mask token) -> decoders / detector, unchanged

Why this uses VideoMAE better:
  * VideoMAE was pretrained on video with 2-frame "tubelets": each token sees a
    pair of frames and attention runs across time. With T = 4 event frames each
    patch gets 2 tokens (early and late half of the window), and attention can
    relate them, so the encoder sees how edges move instead of a summed image.
  * The 1x1 conv that turns 5 bins into T frames starts as linear interpolation
    in time (frame k sits at bin k*(5-1)/(T-1)), copied into 3 channels, so at
    the start each frame really is "the events at that moment"; it stays
    learnable.
  * Both temporal tokens of a patch are kept (stacked as channels, 768*T/2 ->
    256) rather than averaged, so the timing information reaches the fusion layer.
Thermal has no time axis here (one frame per sample), so its encoder is
unchanged from videomae. Everything after the encoders -- fusion, mask token,
decoders, loss weighting, pretraining step, detector -- is reused, so
videomae_t vs videomae compares only how the events are fed.

Cost: the event encoder sees T/2 times more tokens (768 instead of 384 at
256x384 with T = 4); attention cost grows faster than that, so pretraining and
probing are slower than videomae (roughly 1.5-2x).

Use it with:  python run_experiments.py <command> --model videomae_t ...
Quick check:  python videomae_temporal_ae.py   (random weights, no download)
"""
import torch
import torch.nn as nn

from event_dense_ae import FEAT, FusionBottleneck, decoder
from videomae_ae import VIDEOMAE_CHECKPOINT, VideoMAEAE, videomae_encoder

EVENT_FRAMES = 4          # frames in the event clip; must be even (tubelet = 2 frames)


class VideoMAETemporalAE(VideoMAEAE):
    """Same interface as VideoMAEAE / CrossModalAE (forward, encode,
    out_channels, fusion_modules); only the event path differs."""

    def __init__(self, dense_ch, event_bins, imagenet=True, size=(256, 384),
                 checkpoint=VIDEOMAE_CHECKPOINT, event_frames=EVENT_FRAMES):
        nn.Module.__init__(self)               # build our own parts (no double download)
        if size[0] % 16 or size[1] % 16:
            raise ValueError(f"VideoMAE needs H and W divisible by 16, got {size}")
        if event_frames < 2 or event_frames % 2:
            raise ValueError(f"event_frames must be even and >= 2, got {event_frames}")
        self.size, self.dense_ch, self.event_frames = tuple(size), dense_ch, event_frames
        self.enc_event = videomae_encoder(size, imagenet, checkpoint, num_frames=event_frames)
        self.enc_dense = videomae_encoder(size, imagenet, checkpoint, num_frames=2)
        D = self.enc_event.config.hidden_size
        self.event_steps = event_frames // self.enc_event.config.tubelet_size   # tokens per patch

        # 5 time bins -> T frames x 3 channels, starting as linear interpolation in time
        self.event_in = nn.Conv2d(event_bins, 3 * event_frames, 1, bias=False)
        with torch.no_grad():
            w = torch.zeros(3 * event_frames, event_bins)
            for k in range(event_frames):
                t = k * (event_bins - 1) / (event_frames - 1)
                lo = int(t)
                hi = min(lo + 1, event_bins - 1)
                a = t - lo
                w[3 * k:3 * k + 3, lo] += 1 - a
                w[3 * k:3 * k + 3, hi] += a
            self.event_in.weight.copy_(w.view(3 * event_frames, event_bins, 1, 1))

        self.proj_event = nn.Sequential(nn.Conv2d(D * self.event_steps, FEAT, 1, bias=False),
                                        nn.BatchNorm2d(FEAT), nn.ReLU(inplace=True))
        self.proj_dense = nn.Sequential(nn.Conv2d(D, FEAT, 1, bias=False), nn.BatchNorm2d(FEAT),
                                        nn.ReLU(inplace=True))
        self.fuse = FusionBottleneck()
        self.dec_event = decoder(event_bins)
        self.dec_dense = decoder(dense_ch)

    def _event_map(self, ev):
        """(B, bins, H, W) -> (B, D * event_steps, H/16, W/16)."""
        B, _, H, W = ev.shape
        clip = self.event_in(ev).view(B, self.event_frames, 3, H, W)      # (B, T, 3, H, W)
        tok = self.enc_event(pixel_values=clip.contiguous()).last_hidden_state  # (B, steps*h*w, D)
        h, w = H // 16, W // 16
        D = tok.shape[-1]
        # HF VideoMAE orders tokens time step first, then rows, then columns
        fmap = tok.transpose(1, 2).reshape(B, D, self.event_steps, h, w)
        return fmap.reshape(B, D * self.event_steps, h, w)                 # stack time as channels

    def _features(self, x, enc, proj, is_event):
        if is_event:
            return proj(self._event_map(x))
        return super()._features(x, enc, proj, is_event)                   # thermal: as in videomae


if __name__ == "__main__":      # quick shape check: python videomae_temporal_ae.py
    from event_dense_ae import pretrain_step
    m = VideoMAETemporalAE(dense_ch=1, event_bins=5, imagenet=False, size=(256, 384))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    ev, dn = torch.randn(2, 5, 256, 384), torch.randn(2, 1, 256, 384)
    print("encode ->", tuple(m.encode(ev, dn).shape))
    for hide in ("dense", "event"):
        print(f"forward hide={hide} ->", tuple(m(ev, dn, hide).shape))
    print("pretrain step loss", round(pretrain_step(m, opt, ev, dn, "e2d", "ego"), 4))
    print(f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f} M parameters")
