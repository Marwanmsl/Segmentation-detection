Pure AI-Based Semantic Segmentation Using SegFormer

Developed a real-time semantic segmentation application using NVIDIA SegFormer-B0, PyTorch, Hugging Face Transformers, and OpenCV. The system performs pixel-level scene understanding by classifying individual pixels into semantic categories, enabling accurate identification and visualization of objects and regions in live camera streams.

The implementation uses the NVIDIA SegFormer-B0 model, pretrained and fine-tuned on the ADE20K dataset. It processes live video frames, extracts semantic features, generates pixel-wise segmentation predictions, and overlays the resulting segmentation masks onto the original camera feed.

### Key Features

- **Pixel-Level Classification:** Classifies individual pixels into semantic categories rather than simply detecting objects using bounding boxes.
- **Pretrained AI Model:** Integrates NVIDIA SegFormer-B0 fine-tuned on ADE20K for multi-class scene understanding.
- **Person Segmentation:** Identifies the person category using the ADE20K class index and highlights the segmented region with a green overlay.
- **Real-Time Camera Processing:** Processes continuous video streams using OpenCV.
- **GPU Acceleration:** Automatically detects CUDA availability and uses GPU acceleration when supported.
- **Segmentation Visualization:** Combines original camera frames with predicted segmentation masks to produce an intuitive visual output.

### Technologies Used
Python, PyTorch, NVIDIA SegFormer-B0, Hugging Face Transformers, ADE20K Dataset, OpenCV, NumPy, CUDA.

### Application Areas
Human segmentation, intelligent surveillance, scene understanding, robotics, autonomous systems, and computer vision applications.
