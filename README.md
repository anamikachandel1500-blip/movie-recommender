# 🎬 Movie Recommender System

A content-based movie recommendation system built with Python and Machine Learning.

The system recommends movies based on the similarity between their genres and plot descriptions.

## 📌 Project Overview

This project uses a movie dataset containing thousands of movies.

For this project, the **1,000 most popular movies** are selected.

When a user enters a movie title, the system analyzes its genre and plot description and recommends the **5 most similar movies**.

## 🧠 Machine Learning Used

### 1. TF-IDF

TF-IDF (Term Frequency-Inverse Document Frequency) converts movie text into numerical vectors.

The system uses:

- Movie genres
- Movie plot/overview

These are combined to represent each movie.

### 2. Cosine Similarity

Cosine similarity measures how similar two movie vectors are.

A higher similarity score means the movies have more similar content.

## ⚙️ How It Works

```text
Movie Dataset
      ↓
Data Cleaning
      ↓
Select 1,000 Popular Movies
      ↓
Combine Genre + Plot
      ↓
TF-IDF Vectorization
      ↓
Cosine Similarity
      ↓
Find Similar Movies
      ↓
Top 5 Recommendations