# Resume Screening System

An AI-powered resume screening system that automatically analyzes and ranks candidates based on their skills, experience, and education against job requirements.

## Features

- **Resume Parsing**: Extract structured information from PDF and DOCX files
- **Skill Matching**: Compare candidate skills against job requirements
- **Candidate Ranking**: Multi-factor scoring algorithm for candidate evaluation
- **Semantic Analysis**: Advanced text similarity matching
- **Web Interface**: User-friendly dashboard for uploading and viewing results
- **Export Results**: Download screening results in JSON format

## Technology Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5, Tailwind CSS, JavaScript
- **NLP**: spaCy, NLTK, scikit-learn
- **Document Processing**: PyPDF2, python-docx
- **Machine Learning**: TF-IDF Vectorization, Cosine Similarity

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd "Resume screening system"
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # or
   source venv/bin/activate  # On macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download spaCy model**
   ```bash
   python -m spacy download en_core_web_sm
   ```

5. **Download NLTK data** (automatically handled on first run)
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
   ```

## Usage

1. **Start the application**
   ```bash
   python app.py
   ```

2. **Open the web interface**
   Navigate to `http://localhost:5000` in your browser

3. **Upload and analyze resumes**
   - Upload a resume file (PDF or DOCX)
   - Enter the job description
   - Specify required skills (comma-separated)
   - Click "Analyze Resume" to get results

## API Endpoints

### POST /upload
Upload and analyze a resume file.

**Request:**
- `file`: Resume file (PDF or DOCX)
- `job_description`: Job description text
- `required_skills`: Comma-separated list of required skills

**Response:**
```json
{
  "candidate_name": "John Doe",
  "email": "john@example.com",
  "phone": "+1234567890",
  "experience": "5 years of software development...",
  "education": "Bachelor of Science in Computer Science...",
  "skills": ["Python", "JavaScript", "SQL"],
  "skill_match_score": 85.5,
  "overall_score": 78.2,
  "recommendation": "Good Match - Recommended"
}
```

### GET /health
Health check endpoint.

**Response:**
```json
{
  "status": "healthy"
}
```

## Project Structure

```
Resume screening system/
├── app.py                 # Main Flask application
├── resume_parser.py       # Resume text parsing and information extraction
├── skill_matcher.py       # Skill matching and comparison logic
├── candidate_ranker.py    # Candidate ranking and scoring algorithm
├── requirements.txt       # Python dependencies
├── templates/
│   └── index.html        # Web interface
├── uploads/              # Temporary file storage
└── README.md            # This file
```

## Algorithm Details

### Resume Parsing
- Extracts text from PDF and DOCX files
- Uses spaCy for Named Entity Recognition
- Identifies contact information, skills, experience, and education

### Skill Matching
- Normalizes skill names for better matching
- Handles common skill variations and abbreviations
- Calculates match percentage based on required vs found skills

### Candidate Ranking
- **Skill Match (40%)**: Direct skill matching score
- **Experience (25%)**: Experience relevance and years of experience
- **Education (15%)**: Education level and degree requirements
- **Semantic Match (20%)**: Text similarity using TF-IDF and cosine similarity

### Scoring Categories
- **85-100%**: Strong Match - Highly Recommended
- **70-84%**: Good Match - Recommended
- **55-69%**: Potential Match - Consider
- **40-54%**: Weak Match - Review with Caution
- **0-39%**: Poor Match - Not Recommended

## Supported File Formats

- **PDF**: .pdf files (text-based)
- **Microsoft Word**: .docx files

## Configuration

### Weights Configuration
You can adjust the ranking weights in `candidate_ranker.py`:

```python
self.weights = {
    'skill_match': 0.4,      # 40% weight for skill matching
    'experience': 0.25,      # 25% weight for experience relevance
    'education': 0.15,       # 15% weight for education
    'semantic_match': 0.2     # 20% weight for semantic similarity
}
```

### Skill Normalization
Add new skill variations in `skill_matcher.py` under the `_normalize_skill` method.

## Troubleshooting

### Common Issues

1. **spaCy model not found**
   ```bash
   python -m spacy download en_core_web_sm
   ```

2. **NLTK data missing**
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
   ```

3. **PDF parsing issues**
   - Ensure PDF files are text-based (not scanned images)
   - Try converting scanned PDFs to text using OCR tools

4. **Memory issues with large files**
   - System processes files in memory
   - Consider file size limits for production use

## Future Enhancements

- [ ] Database integration for candidate storage
- [ ] Batch processing of multiple resumes
- [ ] Advanced machine learning models
- [ ] Integration with ATS systems
- [ ] Email notifications for candidates
- [ ] Custom scoring templates
- [ ] Multi-language support

## License

This project is open source and available under the MIT License.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Support

For issues and questions, please open an issue on the GitHub repository.
