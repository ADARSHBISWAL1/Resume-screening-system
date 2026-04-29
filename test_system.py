#!/usr/bin/env python3
"""
Test script for the Resume Screening System
"""

import sys
import os

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import flask
        print("✓ Flask imported successfully")
    except ImportError as e:
        print(f"✗ Flask import failed: {e}")
        return False
    
    try:
        import nltk
        print("✓ NLTK imported successfully")
    except ImportError as e:
        print(f"✗ NLTK import failed: {e}")
        return False
    
    try:
        import spacy
        print("✓ spaCy imported successfully")
    except ImportError as e:
        print(f"✗ spaCy import failed: {e}")
        return False
    
    try:
        from PyPDF2 import PdfReader
        print("✓ PyPDF2 imported successfully")
    except ImportError as e:
        print(f"✗ PyPDF2 import failed: {e}")
        return False
    
    try:
        import docx
        print("✓ python-docx imported successfully")
    except ImportError as e:
        print(f"✗ python-docx import failed: {e}")
        return False
    
    try:
        import sklearn
        print("✓ scikit-learn imported successfully")
    except ImportError as e:
        print(f"✗ scikit-learn import failed: {e}")
        return False
    
    return True

def test_spacy_model():
    """Test if spaCy English model is available"""
    print("\nTesting spaCy model...")
    
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        print("✓ spaCy English model loaded successfully")
        
        # Test basic functionality
        doc = nlp("This is a test sentence.")
        print(f"✓ spaCy processed {len(doc)} tokens")
        
        return True
    except OSError as e:
        print(f"✗ spaCy model not found: {e}")
        print("Please run: python -m spacy download en_core_web_sm")
        return False

def test_nltk_data():
    """Test if NLTK data is available"""
    print("\nTesting NLTK data...")
    
    try:
        import nltk
        nltk.data.find('tokenizers/punkt')
        print("✓ NLTK punkt tokenizer available")
    except LookupError:
        print("✗ NLTK punkt tokenizer not found")
        print("Downloading NLTK data...")
        try:
            nltk.download('punkt')
            nltk.download('stopwords')
            print("✓ NLTK data downloaded successfully")
        except Exception as e:
            print(f"✗ NLTK data download failed: {e}")
            return False
    
    try:
        nltk.data.find('corpora/stopwords')
        print("✓ NLTK stopwords available")
    except LookupError:
        print("✗ NLTK stopwords not found")
        return False
    
    return True

def test_resume_parser():
    """Test resume parser functionality"""
    print("\nTesting resume parser...")
    
    try:
        from resume_parser import ResumeParser
        parser = ResumeParser()
        print("✓ ResumeParser instantiated successfully")
        
        # Test with sample text
        sample_text = """
        John Doe
        Email: john.doe@email.com
        Phone: (123) 456-7890
        
        Education:
        Bachelor of Science in Computer Science
        University of Technology
        
        Experience:
        5 years of software development experience
        Python, JavaScript, SQL
        
        Skills:
        Python, JavaScript, React, Node.js, SQL, AWS
        """
        
        # Mock file processing by testing text processing
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(sample_text)
        skills = parser._extract_skills(doc)
        print(f"✓ Extracted {len(skills)} skills: {skills}")
        
        return True
    except Exception as e:
        print(f"✗ Resume parser test failed: {e}")
        return False

def test_skill_matcher():
    """Test skill matcher functionality"""
    print("\nTesting skill matcher...")
    
    try:
        from skill_matcher import SkillMatcher
        matcher = SkillMatcher()
        print("✓ SkillMatcher instantiated successfully")
        
        # Test skill matching
        resume_skills = ['python', 'javascript', 'react', 'sql']
        required_skills = ['python', 'java', 'sql', 'aws']
        
        result = matcher.match_skills(resume_skills, required_skills)
        print(f"✓ Skill matching completed")
        print(f"  Match score: {result['match_score']}%")
        print(f"  Matched skills: {result['matched_skills']}")
        print(f"  Missing skills: {result['missing_skills']}")
        
        return True
    except Exception as e:
        print(f"✗ Skill matcher test failed: {e}")
        return False

def test_candidate_ranker():
    """Test candidate ranker functionality"""
    print("\nTesting candidate ranker...")
    
    try:
        from candidate_ranker import CandidateRanker
        ranker = CandidateRanker()
        print("✓ CandidateRanker instantiated successfully")
        
        # Test ranking
        resume_data = {
            'name': 'John Doe',
            'email': 'john@example.com',
            'phone': '123-456-7890',
            'experience': '5 years of software development',
            'education': 'Bachelor of Science in Computer Science',
            'skills': ['python', 'javascript', 'sql'],
            'raw_text': 'John Doe has 5 years of experience in software development...'
        }
        
        job_description = "Looking for a software developer with Python and SQL experience"
        skill_match_result = {'match_score': 75}
        
        result = ranker.rank_candidate(resume_data, job_description, skill_match_result)
        print(f"✓ Candidate ranking completed")
        print(f"  Overall score: {result['overall_score']}%")
        print(f"  Recommendation: {result['recommendation']}")
        
        return True
    except Exception as e:
        print(f"✗ Candidate ranker test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 50)
    print("Resume Screening System - Test Suite")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_spacy_model,
        test_nltk_data,
        test_resume_parser,
        test_skill_matcher,
        test_candidate_ranker
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        print("\nTo start the application:")
        print("python app.py")
        print("\nThen open: http://localhost:5000")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        print("\nMake sure to install all dependencies:")
        print("pip install -r requirements.txt")
        print("python -m spacy download en_core_web_sm")
    
    print("=" * 50)

if __name__ == "__main__":
    main()
