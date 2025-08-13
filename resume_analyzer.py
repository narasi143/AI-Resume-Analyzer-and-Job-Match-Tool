import streamlit as st
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Title
st.title("📄 AI Resume Analyzer & Job Match Tool")

# User inputs
st.subheader("Upload Your Resume Text")
resume_text = st.text_area("Paste your resume content here")

st.subheader("Paste Job Description")
job_desc = st.text_area("Paste the job description here")

if st.button("Analyze Match"):
    if resume_text.strip() and job_desc.strip():
        # Preprocess text
        def preprocess(text):
            text = text.lower()
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            return text

        resume_clean = preprocess(resume_text)
        job_clean = preprocess(job_desc)

        # Convert text to vectors
        vectorizer = CountVectorizer().fit_transform([resume_clean, job_clean])
        vectors = vectorizer.toarray()

        # Calculate similarity
        similarity_score = cosine_similarity([vectors[0]], [vectors[1]])[0][0] * 100

        st.success(f"Match Score: {similarity_score:.2f}%")

        # Skill gap detection
        resume_words = set(resume_clean.split())
        job_words = set(job_clean.split())
        missing_skills = job_words - resume_words

        if missing_skills:
            st.warning(f"Suggested Skills to Learn: {', '.join(list(missing_skills)[:10])}")
        else:
            st.info("You have all the mentioned skills! 🎉")
    else:
        st.error("Please paste both resume text and job description.")
