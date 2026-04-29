import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from PyPDF2 import PdfReader
from docx import Document
import spacy

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class ResumeParser:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.stop_words = set(stopwords.words('english'))
        
    def parse_resume(self, filepath):
        """Parse resume and extract structured information"""
        
        # Extract text from file
        text = self._extract_text(filepath)
        
        # Process with spaCy
        doc = self.nlp(text)
        
        # Extract information
        resume_data = {
            'name': self._extract_name(text),
            'email': self._extract_email(text),
            'phone': self._extract_phone(text),
            'education': self._extract_education(text),
            'experience': self._extract_experience(text),
            'skills': self._extract_skills(doc),
            'raw_text': text
        }
        
        return resume_data
    
    def _extract_text(self, filepath):
        """Extract text from PDF or DOCX file"""
        if filepath.endswith('.pdf'):
            return self._extract_pdf_text(filepath)
        elif filepath.endswith('.docx'):
            return self._extract_docx_text(filepath)
        else:
            raise ValueError("Unsupported file format")
    
    def _extract_pdf_text(self, filepath):
        """Extract text from PDF file"""
        text = ""
        try:
            with open(filepath, 'rb') as file:
                reader = PdfReader(file)
                for page in reader.pages:
                    text += page.extract_text()
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return ""
        return text
    
    def _extract_docx_text(self, filepath):
        """Extract text from DOCX file"""
        text = ""
        try:
            doc = Document(filepath)
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
        except Exception as e:
            print(f"Error reading DOCX: {e}")
            return ""
        return text
    
    def _extract_name(self, text):
        """Extract candidate name from resume"""
        # Simple heuristic: first line often contains name
        lines = text.strip().split('\n')
        for line in lines[:3]:  # Check first 3 lines
            line = line.strip()
            # Remove common non-name elements
            if len(line.split()) >= 2 and len(line) < 50:
                # Check if it looks like a name (2-3 words, each starting with capital)
                words = line.split()
                if all(word[0].isupper() for word in words if word.isalpha()):
                    return line
        return "Unknown"
    
    def _extract_email(self, text):
        """Extract email address"""
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        match = re.search(email_pattern, text)
        return match.group() if match else ""
    
    def _extract_phone(self, text):
        """Extract phone number"""
        phone_pattern = r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        match = re.search(phone_pattern, text)
        return match.group() if match else ""
    
    def _extract_education(self, text):
        """Extract education information"""
        education_keywords = ['education', 'degree', 'university', 'college', 'bachelor', 'master', 'phd', 'diploma']
        lines = text.lower().split('\n')
        
        education_text = []
        capturing = False
        
        for line in lines:
            if any(keyword in line for keyword in education_keywords):
                capturing = True
                education_text.append(line.strip())
            elif capturing and line.strip():
                # Stop capturing when we hit a different section
                if any(keyword in line for keyword in ['experience', 'work', 'skills', 'projects']):
                    break
                education_text.append(line.strip())
        
        return ' '.join(education_text[:5])  # Limit to first 5 lines
    
    def _extract_experience(self, text):
        """Extract work experience information"""
        experience_keywords = ['experience', 'work', 'employment', 'job', 'career']
        lines = text.lower().split('\n')
        
        experience_text = []
        capturing = False
        
        for line in lines:
            if any(keyword in line for keyword in experience_keywords):
                capturing = True
                experience_text.append(line.strip())
            elif capturing and line.strip():
                # Stop capturing when we hit a different section
                if any(keyword in line for keyword in ['education', 'skills', 'projects', 'certification']):
                    break
                experience_text.append(line.strip())
        
        return ' '.join(experience_text[:10])  # Limit to first 10 lines
    
    def _extract_skills(self, doc):
        """Extract technical skills from resume"""
        # Common technical skills keywords
        tech_skills = [
            'python', 'java', 'javascript', 'react', 'node.js', 'html', 'css',
            'sql', 'mongodb', 'mysql', 'postgresql', 'aws', 'azure', 'docker',
            'kubernetes', 'git', 'linux', 'windows', 'machine learning', 'ai',
            'data science', 'tensorflow', 'pytorch', 'numpy', 'pandas',
            'flask', 'django', 'spring', 'angular', 'vue', 'typescript',
            'c++', 'c#', '.net', 'php', 'ruby', 'swift', 'kotlin', 'scala',
            'r', 'matlab', 'tableau', 'power bi', 'excel', 'word', 'powerpoint'
        ]
        
        found_skills = set()
        
        # Extract skills using spaCy NER and pattern matching
        for token in doc:
            if token.text.lower() in tech_skills:
                found_skills.add(token.text.lower())
        
        # Also check for multi-word skills
        text_lower = doc.text.lower()
        for skill in tech_skills:
            if ' ' in skill and skill in text_lower:
                found_skills.add(skill)
        
        return list(found_skills)
