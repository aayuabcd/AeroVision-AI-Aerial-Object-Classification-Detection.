\# AeroVision AI

\### AI-Powered Aerial Object Classification, Detection \& Visual Analytics



\*\*AeroVision AI\*\* is a computer vision platform designed to classify aerial images into Bird and Drone categories and support object detection and visual analysis using deep learning.



\## Overview



AeroVision AI combines deep learning, computer vision and an interactive dashboard to analyze aerial imagery.



The platform includes:

\- CNN-based Bird and Drone image classification.

\- YOLO-based object detection module.

\- Dataset exploration.

\- Model laboratory.

\- Performance analytics.

\- Interactive Streamlit dashboard.



\## Problem Statement



Birds and drones can appear visually similar in aerial images. Manual identification can be time-consuming and difficult. AeroVision AI explores the use of deep learning to automate image classification and support aerial object analysis.



\## Objectives



\- Build a Bird and Drone image classification system.

\- Implement a custom CNN using PyTorch.

\- Develop an object detection pipeline using YOLO.

\- Evaluate classification performance using standard metrics.

\- Provide an interactive interface for image analysis.

\- Visualize dataset statistics and model results.



\## Technologies Used



| Category | Technologies |

|---|---|

| Language | Python 3.11 |

| Deep Learning | PyTorch, Torchvision |

| Object Detection | Ultralytics YOLO |

| Data Processing | NumPy, Pandas |

| Visualization | Matplotlib |

| Evaluation | Scikit-learn |

| Interface | Streamlit |

| Tools | VS Code, Git, GitHub |



\## CNN Classification Model



The custom `BirdDroneCNN` model uses four convolutional feature extraction stages with 32, 64, 128 and 256 channels, followed by fully connected classification layers.



The model has approximately 422,530 parameters and predicts two classes:



\- Bird

\- Drone



\### Classification Results



Measured performance on the held-out test dataset:



| Metric | Result |

|---|---:|

| Accuracy | 84.19% |

| Precision | 85.09% |

| Recall | 84.19% |

| F1-score | 83.85% |



\### Class-wise Results



| Class | Precision | Recall | F1-score |

|---|---:|---:|---:|

| Bird | 0.81 | 0.94 | 0.87 |

| Drone | 0.91 | 0.71 | 0.80 |



These metrics describe the CNN classification model, not YOLO object detection.



\## Dataset



\### Classification Dataset



| Split | Images |

|---|---:|

| Training | 2,662 |

| Validation | 442 |

| Testing | 215 |

| \*\*Total\*\* | \*\*3,319\*\* |



Classes: Bird and Drone.



\### Detection Dataset



The detection dataset uses YOLO-format image annotations.



Class mapping:

\- `0`: Bird

\- `1`: Drone



\## Project Modules



1\. \*\*Overview:\*\* Platform summary and dataset statistics.

2\. \*\*Image Classification:\*\* Predicts whether an uploaded image contains a Bird or Drone.

3\. \*\*Object Detection:\*\* Provides object localization using the YOLO detection pipeline.

4\. \*\*Dataset Explorer:\*\* Displays dataset information.

5\. \*\*Model Laboratory:\*\* Model-related information and experimentation.

6\. \*\*Performance Analytics:\*\* Classification metrics and visualizations.

7\. \*\*Project Intelligence:\*\* Project overview and information.



\## System Architecture



```text

&#x20;             AEROVISION AI

&#x20;                   |

&#x20;          Streamlit Dashboard

&#x20;                   |

&#x20;      +------------+------------+

&#x20;      |            |            |

&#x20; Classification Detection  Analytics

&#x20;      |            |            |

&#x20;  Custom CNN    YOLO Model   Evaluation

&#x20;      |            |            |

&#x20;      +------------+------------+

&#x20;                   |

&#x20;            Visual Results

```



\## Project Structure



```text

AeroVision-AI/

├── aerovision/

│   └── model.py

├── assets/

├── datasets/

│   ├── classification/

│   └── detection/

├── frontend/

├── models/

├── notebooks/

├── reports/

├── runs/

├── scripts/

│   ├── train\_detection.py

│   ├── validate\_box\_bounds.py

│   └── validate\_labels.py

├── tests/

├── app.py

├── train.py

├── requirements.txt

├── data.yaml

├── .gitignore

└── README.md

```



\## Installation



\### 1. Clone the repository



```bash

git clone https://github.com/aayuabcd/AeroVision-AI-Aerial-Object-Classification-Detection..git

```



\### 2. Enter the project directory



```bash

cd AeroVision-AI-Aerial-Object-Classification-Detection..

```



\### 3. Create a virtual environment



```bash

python -m venv .venv

```



\### 4. Activate it on Windows



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



\### 5. Install dependencies



```bash

pip install -r requirements.txt

```



\### 6. Run the application



```bash

python -m streamlit run app.py

```



Open the local URL shown in the terminal, usually `http://localhost:8501`.



\*\*Note:\*\* The trained classification weights, detection weights and datasets may need to be obtained separately if they are not included in the repository.



\## Evaluation



The classification model is evaluated using accuracy, precision, recall, F1-score, confusion matrix and classification reports.



The detection model should be evaluated separately using precision, recall, mAP50 and mAP50-95. Do not interpret classification metrics as detection metrics.



\## Potential Applications



\- Aerial wildlife monitoring.

\- Bird and drone image analysis.

\- Environmental monitoring research.

\- Computer vision experimentation.

\- Drone detection research.

\- Smart surveillance research.



\## Future Scope



\- Improve classification accuracy using larger datasets.

\- Fine-tune YOLO for Bird and Drone detection.

\- Add real-time video analysis.

\- Integrate live camera feeds.

\- Optimize inference for edge devices.

\- Add explainable AI visualizations.

\- Expand the number of detectable aerial object categories.



\## Developer



\*\*Aayushi Suryawanshi\*\*  

B.Tech – Computer Science and Engineering



GitHub: https://github.com/aayuabcd



\## License



Educational and research project. A formal open-source license can be added separately.



\---



\*\*AeroVision AI — Bringing Intelligence to Aerial Vision.\*\*

