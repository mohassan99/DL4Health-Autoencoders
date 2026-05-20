# Autoencoders for EHR Feature Learning

PyTorch implementation of three autoencoder variants for unsupervised feature learning over EHR-style clinical data.

**[View Notebook](HW4_Autoencoder.ipynb)** · Part of [DL4Health](https://github.com/mohassan99/DL4Health) · CS 598, UIUC MCS-DS

---

## What this demonstrates

Three autoencoder architectures implemented and compared on the same EHR-style dataset:

**Vanilla Autoencoder** — encoder compresses input to a latent representation; decoder reconstructs input from that representation. Minimizes reconstruction loss (MSE). Establishes the baseline latent space.

**Sparse Autoencoder** — adds an L1 penalty on the latent layer activations. Forces the model to represent each input using only a small number of active units. Produces more interpretable features — each latent dimension tends to correspond to a clinically coherent concept.

**Denoising Autoencoder** — trains on corrupted input (dropout/noise applied to input features), reconstructs the clean original. Forces the model to learn the underlying structure of the data rather than memorizing inputs. More robust representations — directly applicable to claims data where coding is incomplete or inconsistent across providers.

### Key implementation details
- All three share the same encoder-decoder backbone; corruption and regularization differ
- Reconstruction loss (MSE) used throughout; L1 penalty added as regularizer for sparse variant
- Latent representations compared across variants for downstream classification use

---

## Relevance to healthcare payer ML

| Payer use case | How autoencoders apply |
|---|---|
| **Member segmentation** | Unsupervised clustering of members in latent space — finds natural risk/utilization cohorts without labeled data |
| **Feature engineering for risk scoring** | Compress high-dimensional ICD/CPT/NDC feature space into dense representations for downstream classifiers |
| **Claims data noise handling** | Denoising autoencoders learn robust representations despite inconsistent coding across providers and plan years |
| **Anomaly detection (FWA)** | High reconstruction error flags claims that don't fit learned patterns — a common approach to fraud/waste/abuse detection |
| **Population health stratification** | Latent space enables similarity-based member grouping for targeted intervention programs |

---

## Skills demonstrated
`PyTorch` · `Autoencoders` · `Representation Learning` · `Unsupervised Learning` · `Feature Engineering` · `Regularization (L1)` · `Denoising` · `MSE Loss` · `EHR Data` · `Member Segmentation`

## Course
CS 598 — Deep Learning for Healthcare · University of Illinois Urbana-Champaign · MCS-DS (School of Engineering)
