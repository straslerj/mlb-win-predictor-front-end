# MLB Win Predictor Front End
Simple Flask project to display predictions by a machine learning model for Major League Baseball games.

To view the website, visit [https://mlb.jakestrasler.com](https://mlb.jakestrasler.com).

To view what this is all about, visit [https://github.com/straslerj/mlb-win-predictor](https://github.com/straslerj/mlb-win-predictor).

## Configuration
The app reads its settings from `config.env` in the project root (loaded at the top of `app.py`). That file holds secrets and is git-ignored. To set up, copy `config.env.example` to `config.env` and fill in the values.

## Deployment (PythonAnywhere)
1. Clone this repo to a folder in your PythonAnywhere home directory.
2. Create `config.env` in that folder and `pip install -r requirements.txt` in the web app's virtualenv.
3. On the Web tab, point **Source code** and **Working directory** at the folder, update the path in the WSGI file, and click **Reload**.
