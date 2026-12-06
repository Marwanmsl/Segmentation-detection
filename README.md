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






YOLO-Based Instance Segmentation

Developed a real-time object segmentation application using the Ultralytics YOLO framework, PyTorch, NumPy, and OpenCV. The system performs object-level segmentation to identify and separate individual objects within live camera streams, generating pixel-level masks, bounding boxes, and confidence scores.

The implementation integrates a YOLO-based segmentation pipeline to identify people and cell phones. Each detected object receives an individual segmentation mask, allowing the system to distinguish different object categories and visualize their spatial regions.

### Key Features

- **Object Instance Segmentation:** Generates separate pixel-level segmentation masks for detected objects.
- **Multi-Class Detection:** Identifies people and cell phones using their respective COCO class IDs.
- **Confidence Filtering:** Applies a configurable confidence threshold to filter low-confidence predictions.
- **Color-Coded Segmentation:** Highlights people using green overlays and cell phones using red overlays.
- **Bounding Box Visualization:** Displays object boundaries, class labels, and confidence scores.
- **Real-Time Processing:** Continuously processes live camera frames using OpenCV.
- **Visual Object Separation:** Combines segmentation masks with bounding boxes to provide detailed object-level visual information.

### Technologies Used
Python, Ultralytics YOLO, PyTorch, OpenCV, NumPy, COCO Dataset.

### Application Areas
Intelligent surveillance, human detection, mobile device detection, robotics, human-computer interaction, and real-time object perception systems.
