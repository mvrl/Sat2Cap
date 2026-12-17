"""Datasets for region-scale inference.

``RegionDataset``  : satellite tiles on disk -> (preprocessed tensor, (lat, lon))
``DynamicDataset`` : (lat, lon) + a timestamp -> the 12-d encoding ``geo_encoder`` expects

Used by ``evaluations/generate_map_embeddings.py`` and ``evaluations/merge_embeddings.py``
to build zero-shot maps over a region.

Note
----
This module was not published with the original release. It has been reconstructed
from its call sites so that the inference pipeline described in the README runs; the
interfaces match exactly what those scripts consume.
"""

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..utils.preprocess import Preprocess


def parse_lat_lon(path):
    """Pull (lat, lon) out of a tile filename.

    Region tiles are named ``{lat}_{lon}.jpg``. Tiles exported by
    ``evaluations/create_test_img.py`` are named ``{key}_{date_time}_{lat}_{lon}.jpg``,
    so fall back to the trailing pair when the leading pair is not numeric.
    """
    stem = path.split('/')[-1].rsplit('.', 1)[0]
    parts = stem.split('_')
    for pair in ((0, 1), (-2, -1)):
        try:
            return float(parts[pair[0]]), float(parts[pair[1]])
        except (ValueError, IndexError):
            continue
    raise ValueError(f'cannot parse lat/lon from filename: {path}')


class RegionDataset(Dataset):
    """Satellite tiles for one region, preprocessed for the Sat2Cap overhead encoder."""

    def __init__(self, img_paths, transform=None):
        self.img_paths = list(img_paths)
        self.preprocess = Preprocess()
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = self.img_paths[idx]
        img = Image.open(path).convert('RGB')
        if self.transform is not None:
            processed = self.transform(img)
        else:
            processed = self.preprocess.preprocess_overhead([img])[0]
        lat, lon = parse_lat_lon(path)
        location = torch.tensor([lat, lon], dtype=torch.float32)
        return processed, location


class DynamicDataset(Dataset):
    """Geo encodings for a fixed timestamp across many locations.

    Parameters
    ----------
    locations : array-like, shape (N, 2)
        ``(latitude, longitude)`` pairs.
    date_time : str
        Timestamp as ``'YYYY-MM-DD HH:MM:SS.f'``, e.g. ``'2012-05-20 08:00:00.0'``.
    """

    def __init__(self, locations, date_time):
        self.locations = np.asarray(locations, dtype=np.float64).reshape(-1, 2)
        self.date_time = date_time
        self.preprocess = Preprocess()

    def __len__(self):
        return len(self.locations)

    def __getitem__(self, idx):
        lat, lon = self.locations[idx]
        return self.preprocess.get_geo_encode(float(lat), float(lon), self.date_time)
