Title: 
ECG-OralNet: A Hybrid Vision Transformer and CNN-Based System for Predicting 
Cardiovascular and Neural Risks from Oral Health and ECG Patterns 
Abstract 
Poor oral health has been increasingly linked to cardiovascular diseases (CVD) and neural 
complications such as stroke. Studies show that individuals with periodontal diseases face 
up to a 19% higher risk of CVD — rising above 44% in those over 65. Meanwhile, 
electrocardiogram (ECG) data provides critical insights into heart functionality but remains 
underutilized in predictive healthcare analytics. 
This project proposes ECG-OralNet, a hybrid deep learning framework that combines oral 
health indicators and ECG image analysis to enhance early diagnosis and risk prediction of 
cardiovascular and neural diseases. The system integrates the feature extraction 
capability of GoogleNet with the Vision Transformer (ViT) architecture to capture both 
local and long-range dependencies in ECG images, while also incorporating clinical oral 
parameters such as gum health, oral hygiene score, smoking habits, blood pressure, and 
cholesterol levels. 
The dataset for this study is derived from publicly available sources such as the UCI Heart 
Disease dataset, Kaggle ECG Image Datasets, and Oral Health Survey data, or a 
synthetically generated dataset reflecting clinical observations. The model classifies 
patients into multiple risk categories (Normal, Heart Disease, Stroke-Risk, and CVD-High
Risk) and evaluates performance using accuracy, precision, recall, F1-score, and ROC
AUC. 
This system aims to uncover patterns correlating oral and cardiac conditions with 
systemic diseases, enabling early diagnosis, prevention, and personalized treatment 
recommendations. By merging oral-health analytics with ECG-based deep learning, ECG
OralNet demonstrates the potential of multi-modal AI in predictive healthcare and holistic 
disease management. 
Keywords: 
Oral Health, Cardiovascular Disease, Stroke, ECG, Deep Learning, Vision Transformer (ViT), 
GoogleNet, Hybrid CNN, Machine Learning, Predictive Healthcare 
Supporting Biomarkers and ML Features 
Oral Health Factor 
Gum inflammation / 
periodontal infection 
Oral bacterial invasion 
(e.g., P. gingivalis) 
Biological Impact 
Increases systemic 
inflammation (CRP, IL-6, TNF-α) 
Causes atherosclerosis (artery 
hardening) 
Tooth loss & poor hygiene Linked with reduced vagal tone 
(autonomic imbalance) 
Chronic oral pain/stress Raises cortisol, BP 
Detectable ECG Effect 
Alters heart rhythm and 
waveform variability 
Leads to arrhythmia, ischemic 
ECG changes 
Affects HRV (Heart Rate 
Variability) 
ECG shows sympathetic 
dominance (short RR intervals) 
• GoogleNet (CNN): Extracts local ECG waveform patterns — P, QRS, T morphology 
changes related to cardiac stress or inflammation. 
• Vision Transformer (ViT): Captures long-range temporal dependencies — how 
entire ECG cycles change over time, giving global context (heart rhythm trends). 
Category 
Supporting Element 
Medical Link Periodontal inflammation → Systemic 
inflammation → Cardiac stress 
Signal 
Feature 
ECG waveform & HRV abnormalities 
AI Technique CNN + ViT hybrid 
Data Fusion ECG embeddings + Oral health features 
Outcome Predicts early CVD & oral-linked neural risk 
Role 
Biological correlation 
Physiological manifestation 
Local + global ECG pattern 
extraction 
Multi-modal disease 
prediction 
Clinical decision support 
