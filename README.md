# Chapter 05: Image Restoration Using Spatial Filtering

Gaussian and salt-and-pepper noise, restored with Arithmetic Mean, Geometric Mean,
Median and Adaptive Local Noise Reduction filters written from scratch.

| File | Contents |
|---|---|
| `ch05_image_restoration.ipynb` | Full experiment with outputs |
| `restoration.py` | Noise models, filters, metrics |
| `app.py` | Command-line application |
| `images/` | Test images (camera, coins, moon from scikit-image's sample data) |
| `results/` | Figures and metric tables |
| `ch05_report.pdf` | Report |

## Run
    pip install -r requirements.txt
    python app.py --noise gaussian --sigma 20 --size 5
    python app.py --noise saltpepper --density 0.1
    jupyter notebook ch05_image_restoration.ipynb
