# Sentiment Analyzer

Flask web app that classifies text sentiment using support vector machine and Naive Bayes models.

[Open the project](https://sentimental-analyser.vercel.app)

The Flask interface runs both Naive Bayes and SVM against the same input, then displays their classifications and processing times. The bundled models recognize negative, mixed, neutral, and positive text.

## Run locally

Use the Python environment that matches the saved scikit-learn models. The app imports Flask and joblib and loads the classifiers from `models/`. Start it with `python app.py`.

## License

See [LICENSE](LICENSE).
