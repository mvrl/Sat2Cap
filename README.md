# Sat2Cap: Mapping Fine-grained Text Descriptions from Satellite Images
<div align="center">
<img src="sat2cap/Local_prompts_v5b.jpg" width="1000" height="500">
  
[![arXiv](https://img.shields.io/badge/arXiv-2307.15904-red)](https://arxiv.org/abs/2307.15904) </center>
[![Project Page](https://img.shields.io/badge/Project-Website-green)]()

[Aayush Dhakal*](https://scholar.google.com/citations?user=KawjT_8AAAAJ&hl=en),
[Adeel Ahmad](https://adealgis.wixsite.com/adeel-ahmad-geog)
[Subash Khanal](https://subash-khanal.github.io/),
[Srikumar Sastry](https://sites.wustl.edu/srikumarsastry/),
[Hannah Kerner](https://hannah-rae.github.io/),
[Nathan Jacobs](https://jacobsn.github.io/)
</div>

The repository is the official implementation of [Sat2Cap](https://openaccess.thecvf.com/content/CVPR2024W/EarthVision/html/Dhakal_Sat2Cap_Mapping_Fine-Grained_Textual_Descriptions_from_Satellite_Images_CVPRW_2024_paper.html)  [CVPRW, EarthVision 2024, Best Paper Award].
Sat2Cap model solves the mapping problem in a zero-shot approach. Instead of predicting pre-defined attributes for a satellite image, Sat2Cap attempts to learn the
text associated with a given location. 

## 🤗 Pretrained Models

Pretrained Sat2Cap weights are on HuggingFace at **[MVRL/Sat2Cap](https://huggingface.co/MVRL/Sat2Cap)**, also listed in the [MVRL Remote Sensing Foundation Models](https://huggingface.co/collections/MVRL/remote-sensing-foundation-models) collection.

Two files are published, both exported from the same training checkpoint. Pick based on whether you need the dynamic encoder:

| File | Contents | Use it when |
|---|---|---|
| `model.safetensors` | Satellite (overhead) vision encoder only | You just want image embeddings in CLIP space |
| `sat2cap_dual.ckpt` | Vision encoder **+ dynamic (location + time) encoder** | You want to condition embeddings on where/when |

```bash
pip install huggingface_hub
```

### Option 1 — vision encoder only

Loads with `transformers` alone; none of the code in this repo is required.

```python
from transformers import CLIPVisionModelWithProjection

vision_encoder = CLIPVisionModelWithProjection.from_pretrained('MVRL/Sat2Cap').eval()

# img_tensor: (B, 3, 224, 224), preprocessed with the satellite statistics below
embeddings = vision_encoder(img_tensor).image_embeds        # (B, 512)
embeddings = embeddings / embeddings.norm(p=2, dim=-1, keepdim=True)
```

> **Preprocessing matters.** Sat2Cap was trained with satellite-specific normalization, *not* CLIP's defaults. Use `sat2cap.utils.preprocess.Preprocess`, or replicate it: resize to 224, center crop 224, then normalize with `mean=(0.3670, 0.3827, 0.3338)`, `std=(0.2209, 0.1975, 0.1988)`.

### Option 2 — the full model (with the dynamic encoder)

```python
from sat2cap.utils.load_model import load_sat2cap

# Automatically downloads the checkpoint from HuggingFace Hub
model = load_sat2cap(repo_id='MVRL/Sat2Cap', filename='sat2cap_dual.ckpt').eval()
```

Or download the checkpoint first and load it from disk:

```python
from huggingface_hub import hf_hub_download
from sat2cap.utils.load_model import load_sat2cap

ckpt_path = hf_hub_download(repo_id='MVRL/Sat2Cap', filename='sat2cap_dual.ckpt')
model = load_sat2cap(ckpt_path=ckpt_path).eval()
```

#### Accessing the two encoders

```python
model.imo_encoder    # satellite (overhead) vision encoder  -> 512-d
model.geo_encoder    # dynamic location + time encoder      -> 512-d

# The satellite encoder returns (normalized, unnormalized) embeddings
normalized, unnormalized = model.imo_encoder(img_tensor)
```

#### Using the dynamic encoder

The dynamic encoder produces a 512-d vector that is **added to the unnormalized** satellite embedding; the sum is then L2-normalized. It is a conditioning residual, not a standalone location embedding.

```python
import torch
from sat2cap.utils.preprocess import Preprocess

pre = Preprocess()

with torch.no_grad():
    _, overhead = model.imo_encoder(img_tensor)                  # (B, 512)

    geo = pre.get_geo_encode(lat=40.758, long=-73.985,
                             date_time='2012-12-20 23:00:00.0')  # (12,)
    geo = geo.unsqueeze(0).to(overhead.device)

    dynamic = overhead + model.geo_encoder(geo)
    dynamic = dynamic / dynamic.norm(p=2, dim=-1, keepdim=True)   # compare to CLIP text
```

Holding the image fixed and varying `date_time` is what produces Sat2Cap's temporal maps — a winter night and a summer morning at the same place give different embeddings.

<details>
<summary><b>Input layout for <code>geo_encoder</code> (12-d)</b></summary>

`Preprocess.get_geo_encode` builds this for you; the layout is documented for anyone calling the encoder directly.

| Dims | Feature |
|---|---|
| 0-1 | `sin(pi*lat/90)`, `cos(pi*lat/90)` |
| 2-3 | `sin(pi*lon/180)`, `cos(pi*lon/180)` |
| 4-5 | `sin(2pi*y)`, `cos(2pi*y)` where `y = (year - 2015) / 15` |
| 6-7 | `sin(2pi*month/12)`, `cos(2pi*month/12)` |
| 8-9 | `sin(2pi*day/31)`, `cos(2pi*day/31)` |
| 10-11 | `sin(2pi*hour/23)`, `cos(2pi*hour/23)` |

Latitude precedes longitude. Date and time are required — there is no location-only
mode, so pass a fixed timestamp if you only care about location.

</details>

## 🚀 Quick Start: Text-Image Similarity Demo

See [`demo.ipynb`](demo.ipynb) for a full walkthrough that shows how to:

1. Load the pretrained Sat2Cap model from HuggingFace
2. Preprocess a satellite image
3. Compute cosine similarity scores against a list of text prompts
4. Visualize the top-matching text descriptions for your satellite image

```python
import torch
from transformers import AutoTokenizer, CLIPTextModelWithProjection
from sat2cap.utils.load_model import load_sat2cap

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load pretrained model
model = load_sat2cap(repo_id='MVRL/Sat2Cap', filename='sat2cap_dual.ckpt').to(device).eval()

# Load CLIP text encoder
tokenizer = AutoTokenizer.from_pretrained('openai/clip-vit-base-patch32')
text_model = CLIPTextModelWithProjection.from_pretrained('openai/clip-vit-base-patch32').to(device).eval()

# Define text prompts
prompts = ['a photo of a forest', 'a photo of a city center', 'a photo of farmland']

# Encode text prompts
with torch.no_grad():
    tokens = tokenizer(prompts, padding=True, return_tensors='pt').to(device)
    text_embeds = text_model(**tokens).text_embeds
    text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)

# Encode a satellite image (supply your own image tensor preprocessed to 224x224)
# img_tensor shape: (1, 3, 224, 224)
with torch.no_grad():
    img_embeds, _ = model.imo_encoder(img_tensor)

# Compute cosine similarities
similarities = (img_embeds @ text_embeds.T).squeeze(0)
best_match = prompts[similarities.argmax()]
print(f'Best matching description: "{best_match}"')
```

## 🏋️‍♀️ Training
You can use the `run_geo.sh` script to train the Sat2Cap model. All the necessary hyperparameters can be set in the bash script.

## 🔮 Inference
Once you have the trained model use the `generate_map_embedding.py` file under evaluations to generate Sat2Cap embeddings for all images of interest. 
Use `merge_embeddings.py` to add location and temporal input to the generated embeddings. Finally, the `get_similarity.py` file generates similarity values for a given prompt. These similarity values can then be used to create zero-shot maps.

## 📑 Citation

```bibtex
@inproceedings{dhakal2024sat2cap,
  title={Sat2cap: Mapping fine-grained textual descriptions from satellite images},
  author={Dhakal, Aayush and Ahmad, Adeel and Khanal, Subash and Sastry, Srikumar and Kerner, Hannah and Jacobs, Nathan},
  booktitle={IEEE/ISPRS Workshop: Large Scale Computer Vision for Remote Sensing (EARTHVISION)},
  pages={533--542},
  year={2024}
}
```

## 📄 License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.

## 🔍 Additional Links
Check out our lab website for other interesting works on geospatial understanding and mapping:
* Multi-Modal Vision Research Lab (MVRL) - [Link](https://mvrl.cse.wustl.edu/)
* Related Works from MVRL - [Link](https://mvrl.cse.wustl.edu/publications/)
