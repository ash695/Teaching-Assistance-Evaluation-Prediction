# Setup Guide - teaching-assistant-evaluation

## Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Git

## Installation Steps

### 1. Clone the Repository
```bash
git clone https://github.com/ash695/teaching-assistant-evaluation
cd teaching-assistant-evaluation
```

### 2. Create Virtual Environment (Recommended)

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download Dataset

1. Visit the dataset link (see README.md)
2. Download the dataset zip file
3. Extract it to the `data/` directory

Or use the direct download link if available:
```bash
# Example (replace with actual link)
cd data/
wget [dataset-url]
unzip *.zip
cd ..
```

### 5. Run the Project

**Option A: Run Python Script**
```bash
python src/main.py
```

**Option B: Run Jupyter Notebook**
```bash
jupyter notebook notebooks/teaching-assistant-evaluation.ipynb
```

Then open your browser and navigate to the provided localhost URL.

---

## Troubleshooting

### Issue: ModuleNotFoundError
**Solution:** Make sure virtual environment is activated and dependencies are installed
```bash
pip install -r requirements.txt
```

### Issue: Dataset not found
**Solution:** Ensure the data is downloaded and placed in the `data/` directory

### Issue: Jupyter kernel error
**Solution:** Install jupyter kernel for your environment
```bash
python -m ipykernel install --user --name teaching-assistant-evaluation
```

---

## Project Workflow

1. **Load Data** - Read CSV files from data/
2. **EDA** - Exploratory Data Analysis with visualizations
3. **Preprocessing** - Clean, scale, and encode features
4. **Model Training** - Train multiple ML models
5. **Evaluation** - Compare model performance
6. **Results** - Generate reports and visualizations

---

## Expected Output

After running the project, you should see:
- Console output with model performance metrics
- Visualizations saved to `results/` directory
- Classification report and confusion matrices
- Recommendations for best model

---

## Running on Cloud Platforms

### Google Colab
```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Clone repository
!git clone https://github.com/ash695/teaching-assistant-evaluation
%cd teaching-assistant-evaluation

# Install dependencies
!pip install -r requirements.txt

# Run notebook
!jupyter notebook notebooks/teaching-assistant-evaluation.ipynb
```

### Kaggle Notebooks
1. Upload the project files to Kaggle
2. Create a notebook and import the files
3. Run cells sequentially

---

## Development Environment Setup (Optional)

For contributors and developers:

### Install Development Tools
```bash
pip install -r requirements.txt
pip install black flake8 pytest
```

### Code Quality Checks
```bash
# Format code
black src/main.py

# Check code style
flake8 src/main.py

# Run tests (if available)
pytest tests/
```

---

## Tips for Success

1. **Start with EDA** - Understand your data before modeling
2. **Use proper train-test split** - Always validate on unseen data
3. **Scale features** - Many algorithms perform better with scaled data
4. **Try multiple models** - Compare different algorithms
5. **Document your process** - Keep notes on what works and what doesn't
6. **Monitor performance** - Use cross-validation for robust evaluation

---

## Further Learning

- Machine Learning Mastery: https://machinelearningmastery.com/
- Andrew Ng's ML Course: https://www.coursera.org/learn/machine-learning
- StatQuest with Josh Starmer: https://www.youtube.com/c/joshstarmer

---

## Questions or Issues?

Feel free to open an issue on GitHub: https://github.com/ash695/teaching-assistant-evaluation/issues

---

**Good luck with your ML journey!**
