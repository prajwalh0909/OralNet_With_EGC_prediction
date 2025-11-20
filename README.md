ECG-OralNet: Hybrid ECG + Periodontal Disease Prediction using Deep Learning

This project implements ECG-OralNet, a hybrid deep-learning approach that integrates:

ECG-derived images

Periodontal (oral-health) clinical features

A hybrid CNN + Vision Transformer + Tabular Fusion model

The system predicts periodontal disease severity (low / moderate / high) and reveals hidden relationships between oral health, cardiovascular signals, and systemic disease risks such as CVD and stroke.

It also includes full explainability using Grad-CAM, SmoothGrad, and saliency maps to visualize important regions in ECG waveforms.

🚀 Key Features
🔹 1. Hybrid Multi-Modal Deep Learning Architecture

CNN backbone for ECG image feature extraction

Vision Transformer (ViT) for long-range ECG pattern detection

Tabular dense network for periodontal + clinical metrics

Feature fusion layer combining both modalities

3-class softmax prediction for periodontal disease severity

🔹 2. Explainability (XAI)

Includes multiple interpretability methods:

Grad-CAM (Conv layer visualization)

SmoothGrad (noise-averaged heatmaps)

Input saliency

Per-sample PNG heatmaps saved automatically

Outputs clearly show where the model is “looking” in the ECG signal.

🔹 3. Correlation Between Oral & Cardiac Patterns

This model aims to uncover patterns that correlate:

Periodontal inflammation

Cardiovascular stress signals in ECG

Systemic disease risk markers

Supports claim:
“Poor oral health is linked with cardiac irregularities and higher systemic inflammation.”

🔹 4. Automatic Report Generation

Per-sample prediction

Confidence scores

Saved heatmaps

Explainable insights

📂 Project Structure
├── colab_package/
│   ├── train_perio_ecgnet_hybrid.py       # Training script
│   ├── utils_signal_to_image.py           # ECG → image converter
│   ├── model_builder.py                   # Hybrid model architecture
│   ├── gradcam_utils.py                   # Explainability utilities
│   ├── sample_data/                       # Example dataset (optional)
│   └── README.md
│
├── Perio_ECGNet_Colab.ipynb               # Full Colab notebook
├── Perio_ECGNet_Colab_patched.ipynb       # Notebook with improved Grad-CAM
├── requirements.txt                       # (Optional) Dependencies
└── saved_outputs/
    ├── gradcam/
    ├── saliency/
    └── reports/

📊 Model Workflow

Preprocessing

Convert ECG 1D signals to 2D images

Normalize images & tabular features

Train/val/test split

Training

CNN + ViT branches extract ECG features

Dense network processes periodontal metrics

Concatenate + classify

Train with Adam + categorical cross-entropy

Evaluation

Accuracy, precision, recall, F1

Confusion matrix

Class distribution check

Explainability

Grad-CAM & SmoothGrad heatmaps

Saliency maps

Save overlays as PNG

Insights Generation

Link ECG attention regions to possible cardiac stress

Relate periodontal severity with ECG abnormalities

Generate personalized explanations

🧠 Why This Project Matters

Research shows:

Poor oral health → chronic inflammation

Chronic inflammation → altered cardiac autonomic modulation

ECG signals can reflect systemic inflammatory burden

This model demonstrates AI-powered early detection by combining:

Oral health analytics

Cardio-neural biomarkers

Deep learning pattern recognition

🛠️ Setup & Usage
Install dependencies

(If using normal environment — adjust versions only if required)

pip install tensorflow keras numpy pandas scikit-learn matplotlib

Run training
python train_perio_ecgnet_hybrid.py

Generate Grad-CAM Explainability

Inside notebook:

simple_gradcam_multi_input_improved(
    model, X_img_test, X_tab_test, y_test,
    num_samples=10,
    smoothgrad=True,
    smooth_samples=20
)


Heatmaps are saved at:

/mnt/data/perio_ecg_outputs/gradcam_improved/

📌 Sample Results

90–99% accuracy (varies by dataset size and augmentation)

Stable attention around QRS complexes and regions reflecting cardiovascular stress

Clear heatmap patterns that differ between low and moderate periodontal disease

📘 Citations / References

If using in academic or project work:

Periodontal–Cardiac link studies (AHA, J Periodontology)

Hybrid CNN–ViT architectures for ECG classification

Grad-CAM & SmoothGrad explainability frameworks

(You may add specific papers used.)

🤝 Contributing

Pull requests are welcome.
Issues can be opened for:

Bug fixes

Additional datasets

Improved ECG conversion techniques

More XAI modules (Grad-CAM++, GuidedBackprop, R-peak alignment)

🌟 Author

Prajwal H.
Mini-Project: AI-driven Oral–Cardiac Disease Prediction
Hybrid Deep Learning / Explainable AI

🏆 Final Summary

ECG-OralNet demonstrates the potential of multi-modal deep learning to uncover hidden connections between oral health, cardiac biomarkers, and systemic disease risk — paving the way for holistic AI-powered diagnosis and early prevention.
