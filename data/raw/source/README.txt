Place your real emotion dataset here in folder-per-class format.

Expected structure:

source/
  angry/
  disgust/
  fear/
  happy/
  neutral/
  sad/
  surprise/

Each folder should contain the corresponding face images.

Then run:
python run.py prepare --source data/raw/source --test-size 0.2 --seed 42
