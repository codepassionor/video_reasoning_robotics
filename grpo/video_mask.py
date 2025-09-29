# video_mask.py
from dataclasses import dataclass
from typing import Optional, Tuple, Union, List, Dict
import numpy as np
import torch
from PIL import Image
import math

ArrayLike = Union[np.ndarray, torch.Tensor, List[Image.Image]]

@dataclass
class MaskConfig:
    # spatial (pixel) mask
    pixel_mask_ratio: float = 0.3        # fraction of pixels to mask (0-1)
    pixel_mask_mode: str = "random_pixel" # "random_pixel" or "random_block"
    block_size: Optional[int] = 16       # block size for block-mode (pixels)
    per_frame_pixel_mask: bool = True    # whether spatial mask is sampled independently per frame
    mask_value: Union[int, float] = 0    # value to fill masked pixels with (0-255 or 0-1)
    # temporal (frame) mask
    frame_mask_ratio: float = 0.2        # fraction of frames to mask / drop
    temporal_mode: str = "random_drop"   # "random_drop" or "drop_segments" or "keep_k"
    temporal_segment_len: int = 4        # used when temporal_mode == "drop_segments"
    keep_k_frames: Optional[int] = None  # used when temporal_mode == "keep_k"
    # other
    same_spatial_mask_for_all_channels: bool = True
    seed: Optional[int] = None

class VideoMasker:
    def __init__(self, cfg: MaskConfig):
        self.cfg = cfg
        self.rng = np.random.RandomState(cfg.seed) if cfg.seed is not None else np.random

    def _to_numpy(self, frames: ArrayLike) -> np.ndarray:
        if isinstance(frames, torch.Tensor):
            arr = frames.detach().cpu().numpy()
            if arr.ndim == 4 and arr.shape[1] in (1,3,4) and arr.shape[1] <= 4 and arr.shape[1] < arr.shape[2]:
                arr = np.transpose(arr, (0,2,3,1))
            return arr
        if isinstance(frames, list):
            arrs = [np.array(im) for im in frames]
            return np.stack(arrs, axis=0)
        if isinstance(frames, np.ndarray):
            arr = frames
            if arr.ndim == 3:
                # single frame HWC -> add time dim
                arr = arr[None, ...]
            if arr.ndim == 4:
                if arr.shape[1] in (1,3,4) and arr.shape[1] < arr.shape[2]:
                    arr = np.transpose(arr, (0,2,3,1))
            return arr
        raise ValueError("Unsupported frames type: must be torch.Tensor, numpy.ndarray, or list[PIL.Image]")

    def _to_output_type(self, arr: np.ndarray, example_input: ArrayLike) -> ArrayLike:
        if isinstance(example_input, torch.Tensor):
            return torch.from_numpy(arr)
        if isinstance(example_input, list):
            # convert back to list of PIL Images
            return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]
        return arr

    def _random_pixel_mask(self, H:int, W:int, ratio:float) -> np.ndarray:
        total = H*W
        k = int(math.ceil(total * ratio))
        flat_idx = self.rng.choice(total, size=k, replace=False)
        mask = np.ones((H*W,), dtype=np.uint8)
        mask[flat_idx] = 0
        mask = mask.reshape(H,W)
        return mask  # 1 means keep, 0 means masked

    def _random_block_mask(self, H:int, W:int, block_size:int, ratio:float) -> np.ndarray:
        # Sample random blocks until masking ratio reached (simple heuristic)
        mask = np.ones((H,W), dtype=np.uint8)
        total = H*W
        target_masked = int(total * ratio)
        masked = 0
        tries = 0
        max_tries = 10000
        while masked < target_masked and tries < max_tries:
            h0 = self.rng.randint(0, max(1, H - block_size + 1))
            w0 = self.rng.randint(0, max(1, W - block_size + 1))
            h1 = min(H, h0 + block_size)
            w1 = min(W, w0 + block_size)
            slice_area = (h1 - h0) * (w1 - w0)
            new_masked = np.sum(mask[h0:h1, w0:w1] == 1)
            if new_masked > 0:
                mask[h0:h1, w0:w1] = 0
                masked = total - np.sum(mask)
            tries += 1
        return mask

    def apply_pixel_mask_to_frame(self, frame: np.ndarray, mask_2d: np.ndarray) -> np.ndarray:
        # frame: HWC
        if frame.ndim == 2:  # grayscale
            frame = frame[..., None]
        H, W = mask_2d.shape
        if frame.shape[0] != H or frame.shape[1] != W:
            # resize? we won't resize here; assume caller gives consistent shapes
            raise ValueError("Frame and mask shape mismatch")
        if self.cfg.same_spatial_mask_for_all_channels:
            mask_3d = mask_2d[..., None]
        else:
            mask_3d = np.stack([mask_2d]*frame.shape[2], axis=-1)
        out = frame.copy()
        # mask == 0 -> replace by mask_value
        out[mask_3d == 0] = self.cfg.mask_value
        return out

    def sample_spatial_mask(self, H:int, W:int) -> np.ndarray:
        if self.cfg.pixel_mask_mode == "random_pixel":
            return self._random_pixel_mask(H, W, self.cfg.pixel_mask_ratio)
        elif self.cfg.pixel_mask_mode == "random_block":
            return self._random_block_mask(H, W, self.cfg.block_size or 16, self.cfg.pixel_mask_ratio)
        else:
            raise ValueError(f"Unknown pixel_mask_mode: {self.cfg.pixel_mask_mode}")

    def sample_temporal_mask(self, T:int) -> np.ndarray:
        # returns temporal_keep_mask shape (T,) with 1 keep, 0 mask/drop
        if self.cfg.temporal_mode == "random_drop":
            k = int(math.floor(T * (1 - self.cfg.frame_mask_ratio)))
            keep_idx = self.rng.choice(T, size=max(1,k), replace=False)
            mask = np.zeros((T,), dtype=np.uint8)
            mask[keep_idx] = 1
            return mask
        elif self.cfg.temporal_mode == "drop_segments":
            mask = np.ones((T,), dtype=np.uint8)
            n_drop = int(math.floor(T * self.cfg.frame_mask_ratio))
            # drop segments of segment_len
            seg_len = max(1, self.cfg.temporal_segment_len)
            tries = 0
            dropped = 0
            max_tries = 10000
            while dropped < n_drop and tries < max_tries:
                start = self.rng.randint(0, T)
                end = min(T, start + seg_len)
                new_dropped = np.sum(mask[start:end] == 1)
                if new_dropped > 0:
                    mask[start:end] = 0
                    dropped = np.sum(mask == 0)
                tries += 1
            return mask
        elif self.cfg.temporal_mode == "keep_k":
            if self.cfg.keep_k_frames is None:
                raise ValueError("keep_k_frames must be set for temporal_mode='keep_k'")
            k = max(1, min(T, int(self.cfg.keep_k_frames)))
            keep_idx = self.rng.choice(T, size=k, replace=False)
            mask = np.zeros((T,), dtype=np.uint8)
            mask[keep_idx] = 1
            return mask
        else:
            raise ValueError(f"Unknown temporal_mode: {self.cfg.temporal_mode}")

    def mask_video(self, frames: ArrayLike, return_masks: bool = True) -> Tuple[ArrayLike, Dict[str, np.ndarray]]:
        """
        Main entrypoint.

        Args:
            frames: (T,H,W,C) numpy / torch tensor / list[PIL.Image]
            return_masks: whether to return mask maps in dict

        Returns:
            masked_frames (same type as input), masks dict with keys:
                - 'spatial_masks': (T,H,W) binary mask (1 keep, 0 masked)
                - 'temporal_mask': (T,) binary mask (1 keep, 0 masked)
        """
        orig_type = type(frames)
        arr = self._to_numpy(frames)  # (T,H,W,C)
        T, H, W, C = arr.shape

        # temporal mask decides which frames to keep vs mask/drop
        temporal_keep = self.sample_temporal_mask(T)  # 1 means keep; 0 -> masked frame
        # For frames that are "masked" by temporal mask, we can either set all pixels to mask_value
        # or remove frames (here we set to mask_value so temporal length stays same).
        spatial_masks = np.ones((T, H, W), dtype=np.uint8)

        out = arr.copy()
        # Spatial masks: either shared across frames or per-frame
        for t in range(T):
            if self.cfg.per_frame_pixel_mask:
                mask2d = self.sample_spatial_mask(H, W)
            else:
                if t == 0:
                    shared_mask2d = self.sample_spatial_mask(H, W)
                mask2d = shared_mask2d

            spatial_masks[t] = mask2d
            # if temporal_keep[t] == 0: treat as fully masked frame
            if temporal_keep[t] == 0:
                # set whole frame to mask_value
                out[t] = np.ones_like(out[t]) * self.cfg.mask_value
                # set spatial mask to zeros to indicate full masking
                spatial_masks[t] = np.zeros_like(mask2d)
            else:
                out[t] = self.apply_pixel_mask_to_frame(out[t], mask2d)

        masked_out = self._to_output_type(out, frames)
        masks = {"spatial_masks": spatial_masks, "temporal_mask": temporal_keep}
        return masked_out, masks

    def make_pair_original_and_masked(self, frames: ArrayLike) -> Tuple[ArrayLike, ArrayLike, Dict[str, np.ndarray]]:
        """
        Return (orig_frames, masked_frames, masks)
        Useful for pipelines that need both versions.
        """
        # ensure numpy for orig copy
        orig_np = self._to_numpy(frames)
        masked, masks = self.mask_video(orig_np, return_masks=True)
        return self._to_output_type(orig_np, frames), masked, masks
