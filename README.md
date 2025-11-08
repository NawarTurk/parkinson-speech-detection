# Parkinson’s Disease Detection from Speech

This repository contains a Google Colab notebook implementing multiple **speech-based neural network models** to detect Parkinson’s disease (PD) from voice recordings using the [SpeechBrain](https://speechbrain.github.io/) toolkit.

If the notebook does not open properly on GitHub (due to large stored outputs), you can view or run it directly on Colab here:  
👉 [Open full notebook on Colab](https://colab.research.google.com/drive/1aR-NoTNnJ8RwBsB6vgPj1hQsn72rGF0f?usp=sharing)

---

## Project Overview

This project investigates how **acoustic biomarkers** in human speech can help detect early symptoms of Parkinson’s disease.  
Using Italian speech recordings, several deep learning models were trained and compared for binary classification between **Parkinson’s patients (PD)** and **Healthy Controls (HC)**.

### Models Evaluated
- **Wav2Vec2** and **HuBERT** - self-supervised Transformer-based speech models  
- **ECAPA-TDNN** - speaker-embedding model  
- **X-Vector (FBanks and MFCCs)** - feature-based neural embeddings  

---

## Dataset Overview

The dataset consists of speech samples from both Parkinson’s patients and healthy participants, divided into three groups.  
The figure below shows the **gender distribution per group**, highlighting a mild imbalance that helps contextualize later gender-based performance results.

![Gender distribution per group](images/gender_distirbution_by_group.png)

---

## Key Findings

### Model Architecture Effectiveness
- Self-supervised models (**Wav2Vec2**, **HuBERT**) outperform traditional feature-based approaches.  
- **HuBERT** achieves perfect detection for males (0.00 error rate).  
- **Wav2Vec2** achieves perfect detection for females (0.00 error rate).  
- **X-Vector** models remain competitive but have slightly higher error rates overall.

---

### Gender-Specific Performance
Model results show clear gender-related trends:
- **HuBERT** performs best for males (0.00 error rate).  
- **Wav2Vec2** performs best for females (0.00 error rate).  
- **X-Vector with FBanks** performs better for females (0.02) than males (0.07).

![Error rates by gender](images/error_rate_by_gender.png)

---

### Data Augmentation Impact
- Data augmentation consistently improves accuracy across all models.  
- **X-Vector with FBanks** shows the largest improvement, achieving perfect detection for females after augmentation.  
- Augmentation helps capture subtle vocal biomarkers of Parkinson’s disease.

![Effect of data augmentation](images/augmentation_effect.png)

---

### Effect of Model Freezing
- Freezing pre-trained layers significantly reduces performance for **Wav2Vec2** and **HuBERT**.  
- **WavLM** remains stable (~0.13 error) regardless of layer freezing.  
- Indicates that fine-tuning deeper layers is crucial for capturing PD-related acoustic cues.

![Frozen vs unfrozen model performance](images/frozen_models_performance.png)

---

### Batch Size Influence
- Smaller batch sizes (8–16) yield better accuracy for **X-Vector with MFCCs**.  
- Performance drops with larger batches (≥32), likely because smaller updates capture finer acoustic detail.  

---

## Tools and Frameworks
- **SpeechBrain** (PyTorch-based speech toolkit)  
- **Torchaudio**  
- **Google Colab**  
- **Python 3.10+**


