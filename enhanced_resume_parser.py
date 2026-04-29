import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.chunk import ne_chunk
from nltk.tag import pos_tag
from PyPDF2 import PdfReader
from docx import Document
import spacy
from typing import Dict, List, Tuple
import phonenumbers
from datetime import datetime
import calendar

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

try:
    nltk.data.find('chunkers/maxent_ne_chunker')
except LookupError:
    nltk.download('maxent_ne_chunker')

try:
    nltk.data.find('corpora/words')
except LookupError:
    nltk.download('words')

class EnhancedResumeParser:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.stop_words = set(stopwords.words('english'))
        
        # Enhanced skill database with categories
        self.skill_database = {
            'programming': {
                'languages': ['python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'ruby', 'php', 'go', 'rust', 'swift', 'kotlin', 'scala', 'r', 'matlab', 'perl', 'dart'],
                'frameworks': ['react', 'angular', 'vue', 'django', 'flask', 'spring', 'node.js', 'express', 'laravel', 'rails', 'fastapi', 'next.js', 'nuxt.js'],
                'databases': ['sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch', 'cassandra', 'oracle', 'sqlite', 'firebase'],
                'cloud': ['aws', 'azure', 'google cloud', 'gcp', 'heroku', 'digitalocean', 'vercel', 'netlify'],
                'devops': ['docker', 'kubernetes', 'jenkins', 'gitlab', 'ci/cd', 'terraform', 'ansible', 'github actions'],
                'tools': ['git', 'jira', 'confluence', 'slack', 'vscode', 'intellij', 'eclipse', 'postman', 'figma', 'webpack']
            },
            'data_science': {
                'libraries': ['tensorflow', 'pytorch', 'keras', 'scikit-learn', 'pandas', 'numpy', 'matplotlib', 'seaborn', 'plotly'],
                'concepts': ['machine learning', 'deep learning', 'nlp', 'computer vision', 'data analysis', 'statistics', 'data mining'],
                'tools': ['tableau', 'power bi', 'excel', 'sas', 'spss', 'jupyter', 'colab']
            },
            'business': {
                'skills': ['project management', 'product management', 'agile', 'scrum', 'leadership', 'communication', 'marketing', 'sales'],
                'tools': ['salesforce', 'hubspot', 'mailchimp', 'google analytics', 'adobe creative suite']
            }
        }
        
        # Education keywords with levels
        self.education_levels = {
            'phd': ['phd', 'doctorate', 'doctor of philosophy', 'doctoral'],
            'masters': ['master', 'ms', 'm.sc', 'mba', 'm.tech', 'm.eng', 'master of'],
            'bachelors': ['bachelor', 'bs', 'b.sc', 'b.tech', 'b.eng', 'bba', 'bachelor of'],
            'associate': ['associate', 'a.a', 'a.s', 'diploma'],
            'certificate': ['certificate', 'certification', 'certified']
        }
        
        # Experience indicators
        self.experience_indicators = {
            'senior': ['senior', 'sr', 'lead', 'principal', 'head', 'chief'],
            'mid': ['mid-level', 'intermediate', 'experienced'],
            'junior': ['junior', 'jr', 'entry-level', 'intern', 'trainee']
        }
        
    def parse_resume(self, filepath: str) -> Dict:
        """Enhanced resume parsing with improved accuracy"""
        
        # Extract text from file
        text = self._extract_text(filepath)
        
        # Process with spaCy
        doc = self.nlp(text)
        
        # Enhanced information extraction
        resume_data = {
            'name': self._extract_name_enhanced(doc, text),
            'email': self._extract_email_enhanced(text),
            'phone': self._extract_phone_enhanced(text),
            'linkedin': self._extract_linkedin(text),
            'github': self._extract_github(text),
            'education': self._extract_education_enhanced(text),
            'experience': self._extract_experience_enhanced(text),
            'skills': self._extract_skills_enhanced(doc, text),
            'certifications': self._extract_certifications(text),
            'projects': self._extract_projects(text),
            'languages': self._extract_languages(text),
            'years_experience': self._calculate_total_experience(text),
            'experience_level': self._determine_experience_level(text),
            'education_level': self._determine_education_level(text),
            'contact_info_quality': self._validate_contact_info(text),
            'resume_quality_score': self._calculate_resume_quality(text, doc),
            'raw_text': text
        }
        
        return resume_data
    
    def _extract_text(self, filepath: str) -> str:
        """Extract text from PDF or DOCX file with error handling"""
        if filepath.endswith('.pdf'):
            return self._extract_pdf_text(filepath)
        elif filepath.endswith('.docx'):
            return self._extract_docx_text(filepath)
        else:
            raise ValueError("Unsupported file format")
    
    def _extract_pdf_text(self, filepath: str) -> str:
        """Enhanced PDF text extraction with better formatting"""
        text = ""
        try:
            with open(filepath, 'rb') as file:
                reader = PdfReader(file)
                for page_num, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    # Add page separator for better parsing
                    text += f"\n--- PAGE {page_num + 1} ---\n{page_text}\n"
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return ""
        return text
    
    def _extract_docx_text(self, filepath: str) -> str:
        """Enhanced DOCX text extraction with formatting preservation"""
        text = ""
        try:
            doc = Document(filepath)
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text += paragraph.text + "\n"
            
            # Extract tables
            for table in doc.tables:
                text += "\n--- TABLE ---\n"
                for row in table.rows:
                    row_text = " | ".join([cell.text.strip() for cell in row.cells])
                    text += row_text + "\n"
                text += "--- END TABLE ---\n"
                
        except Exception as e:
            print(f"Error reading DOCX: {e}")
            return ""
        return text
    
    def _extract_name_enhanced(self, doc: spacy.tokens.doc.Doc, text: str) -> str:
        """Enhanced name extraction using multiple methods"""
        
        # Method 1: spaCy NER
        for ent in doc.ents:
            if ent.label_ == 'PERSON' and len(ent.text.split()) >= 2 and len(ent.text) < 40:
                # Filter out common non-name entities
                if not any(word in ent.text.lower() for word in ['resume', 'cv', 'curriculum', 'vitae']):
                    return ent.text.strip()
        
        # Method 2: Header analysis - first lines often contain name
        lines = text.strip().split('\n')
        for i, line in enumerate(lines[:5]):
            line = line.strip()
            if len(line.split()) >= 2 and len(line) < 50:
                # Check if it looks like a name (capitalized words)
                words = line.split()
                if all(word[0].isupper() for word in words if word.isalpha() and len(word) > 1):
                    # Verify it's not a job title or other text
                    if not any(keyword in line.lower() for keyword in ['engineer', 'developer', 'manager', 'analyst', 'director', 'coordinator']):
                        return line
        
        # Method 3: Email local part extraction
        email_match = re.search(r'\b([a-zA-Z]+[a-zA-Z0-9._%+-]+)@', text)
        if email_match:
            email_name = email_match.group(1).replace('.', ' ').replace('_', ' ').replace('-', ' ')
            if len(email_name.split()) >= 2:
                return email_name.title()
        
        return "Unknown"
    
    def _extract_email_enhanced(self, text: str) -> str:
        """Enhanced email extraction with validation"""
        email_pattern = r'\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b'
        matches = re.findall(email_pattern, text, re.IGNORECASE)
        
        # Return the first valid email
        for email in matches:
            if self._validate_email(email):
                return email.lower()
        
        return ""
    
    def _validate_email(self, email: str) -> bool:
        """Validate email format"""
        import re
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return re.match(pattern, email) is not None
    
    def _extract_phone_enhanced(self, text: str) -> str:
        """Enhanced phone extraction with international format support"""
        # Multiple phone patterns
        patterns = [
            r'\+?1?[-.\s]?\(?(\d{3})\)?[-.\s]?(\d{3})[-.\s]?(\d{4})',  # US format
            r'\+?(\d{1,3})[-.\s]?(\d{1,4})[-.\s]?(\d{1,4})[-.\s]?(\d{1,9})',  # International
            r'\b\d{10,15}\b'  # Simple digits
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                phone = match.group()
                try:
                    # Parse with phonenumbers library for validation
                    parsed = phonenumbers.parse(phone, None)
                    if phonenumbers.is_valid_number(parsed):
                        return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.INTERNATIONAL)
                except:
                    # Fallback to matched pattern
                    return phone
        
        return ""
    
    def _extract_linkedin(self, text: str) -> str:
        """Extract LinkedIn profile URL"""
        linkedin_pattern = r'linkedin\.com/in/[\w-]+'
        match = re.search(linkedin_pattern, text, re.IGNORECASE)
        if match:
            return f"https://www.{match.group()}"
        return ""
    
    def _extract_github(self, text: str) -> str:
        """Extract GitHub profile URL"""
        github_pattern = r'github\.com/[\w-]+'
        match = re.search(github_pattern, text, re.IGNORECASE)
        if match:
            return f"https://www.{match.group()}"
        return ""
    
    def _extract_education_enhanced(self, text: str) -> Dict:
        """Enhanced education extraction with degree classification"""
        education_info = {
            'degrees': [],
            'institutions': [],
            'graduation_years': [],
            'gpa': [],
            'highest_level': 'none',
            'text_summary': ''
        }
        
        lines = text.lower().split('\n')
        education_section = []
        capturing = False
        
        # Find education section
        for i, line in enumerate(lines):
            if any(keyword in line for keyword in ['education', 'academic', 'degree', 'university', 'college']):
                capturing = True
                education_section.append(line.strip())
            elif capturing:
                # Stop at next major section
                if any(keyword in line for keyword in ['experience', 'work', 'skills', 'projects', 'certification', 'summary']):
                    break
                education_section.append(line.strip())
        
        education_text = ' '.join(education_section)
        education_info['text_summary'] = education_text[:500] + '...' if len(education_text) > 500 else education_text
        
        # Extract degrees
        for level, keywords in self.education_levels.items():
            for keyword in keywords:
                if keyword in education_text:
                    if level not in [d['level'] for d in education_info['degrees']]:
                        education_info['degrees'].append({'level': level, 'keyword_found': keyword})
                    
                    # Update highest level
                    level_hierarchy = ['certificate', 'associate', 'bachelors', 'masters', 'phd']
                    current_index = level_hierarchy.index(level)
                    highest_index = level_hierarchy.index(education_info['highest_level']) if education_info['highest_level'] != 'none' else -1
                    if current_index > highest_index:
                        education_info['highest_level'] = level
        
        # Extract institutions
        institution_patterns = [
            r'university of \w+',
            r'\w+ university',
            r'\w+ college',
            r'\w+ institute',
            r'\w+ polytechnic'
        ]
        
        for pattern in institution_patterns:
            matches = re.findall(pattern, education_text)
            education_info['institutions'].extend(matches)
        
        # Extract graduation years
        year_matches = re.findall(r'\b(19|20)\d{2}\b', education_text)
        education_info['graduation_years'] = list(set(year_matches))
        
        # Extract GPA
        gpa_matches = re.findall(r'gpa[:\s]*([0-3]\.\d{1,2}|4\.0)', education_text)
        education_info['gpa'] = gpa_matches
        
        return education_info
    
    def _extract_experience_enhanced(self, text: str) -> Dict:
        """Enhanced experience extraction with company and role detection"""
        experience_info = {
            'companies': [],
            'roles': [],
            'durations': [],
            'responsibilities': [],
            'text_summary': ''
        }
        
        lines = text.lower().split('\n')
        experience_section = []
        capturing = False
        
        # Find experience section
        for i, line in enumerate(lines):
            if any(keyword in line for keyword in ['experience', 'work', 'employment', 'career', 'professional']):
                capturing = True
                experience_section.append(line.strip())
            elif capturing:
                # Stop at next major section
                if any(keyword in line for keyword in ['education', 'skills', 'projects', 'certification', 'summary']):
                    break
                experience_section.append(line.strip())
        
        experience_text = ' '.join(experience_section)
        experience_info['text_summary'] = experience_text[:500] + '...' if len(experience_text) > 500 else experience_text
        
        # Extract companies (common company name patterns)
        company_patterns = [
            r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',  # Two words with capital letters
            r'\b[A-Z][a-z]+ [A-Z][a-z]+ [A-Z][a-z]+\b',  # Three words
        ]
        
        for pattern in company_patterns:
            matches = re.findall(pattern, experience_text)
            # Filter out common non-company words
            valid_companies = [match for match in matches if not any(word in match.lower() for word in ['team', 'group', 'department', 'division'])]
            experience_info['companies'].extend(valid_companies[:10])  # Limit to 10 companies
        
        # Extract roles/job titles
        role_keywords = [
            'engineer', 'developer', 'manager', 'analyst', 'director', 'coordinator',
            'specialist', 'consultant', 'architect', 'designer', 'administrator',
            'lead', 'head', 'chief', 'senior', 'junior', 'principal'
        ]
        
        for keyword in role_keywords:
            pattern = rf'\b(\w*\s*)?{keyword}\b'
            matches = re.findall(pattern, experience_text)
            experience_info['roles'].extend([match + keyword for match in matches])
        
        # Extract durations
        duration_patterns = [
            r'(\d+)\s*(?:years?|yrs?)',
            r'(\d+)\s*(?:months?|mos?)',
            r'(\d{1,2})/(\d{4})\s*-\s*(\d{1,2})/(\d{4})',  # Date ranges
            r'(\d{4})\s*-\s*(\d{4})'
        ]
        
        for pattern in duration_patterns:
            matches = re.findall(pattern, experience_text)
            experience_info['durations'].extend([str(match) for match in matches])
        
        return experience_info
    
    def _extract_skills_enhanced(self, doc: spacy.tokens.doc.Doc, text: str) -> Dict:
        """Enhanced skill extraction with categorization"""
        skills_info = {
            'programming': [],
            'data_science': [],
            'business': [],
            'all_skills': [],
            'confidence_scores': {}
        }
        
        text_lower = text.lower()
        
        # Extract skills by category
        for category, subcategories in self.skill_database.items():
            for subcategory, skills in subcategories.items():
                for skill in skills:
                    # Multiple matching methods
                    found = False
                    confidence = 0.0
                    
                    # Exact match
                    if skill in text_lower:
                        found = True
                        confidence = 0.9
                    
                    # Partial match
                    elif any(skill_part in text_lower for skill_part in skill.split()):
                        found = True
                        confidence = 0.7
                    
                    # Abbreviation match
                    elif skill.upper() in text.upper():
                        found = True
                        confidence = 0.8
                    
                    if found and skill not in skills_info[category]:
                        skills_info[category].append(skill)
                        skills_info['all_skills'].append(skill)
                        skills_info['confidence_scores'][skill] = confidence
        
        # Additional skill extraction using spaCy
        for token in doc:
            if token.pos_ in ['NOUN', 'PROPN'] and not token.is_stop and not token.is_punct:
                token_text = token.text.lower()
                if len(token_text) > 2 and token.text[0].isupper():
                    # Check if it might be a skill
                    if any(char.isupper() for char in token_text):
                        if token_text not in skills_info['all_skills']:
                            skills_info['all_skills'].append(token_text)
                            skills_info['confidence_scores'][token_text] = 0.5
        
        return skills_info
    
    def _extract_certifications(self, text: str) -> List[str]:
        """Extract professional certifications"""
        certification_keywords = [
            'certified', 'certificate', 'certification', 'pmp', 'cfa', 'cpa',
            'aws certified', 'google certified', 'microsoft certified',
            'oracle certified', 'cisco certified', 'comptia'
        ]
        
        certifications = []
        text_lower = text.lower()
        
        for keyword in certification_keywords:
            if keyword in text_lower:
                # Extract the full certification name
                pattern = rf'([^.]*{keyword}[^.]*)'
                matches = re.findall(pattern, text_lower)
                certifications.extend([match.strip() for match in matches])
        
        return list(set(certifications))
    
    def _extract_projects(self, text: str) -> List[str]:
        """Extract project information"""
        project_keywords = ['project', 'portfolio', 'work', 'achievement']
        projects = []
        
        lines = text.split('\n')
        for i, line in enumerate(lines):
            if any(keyword in line.lower() for keyword in project_keywords):
                # Get next few lines as project details
                project_details = [line.strip()]
                for j in range(i+1, min(i+4, len(lines))):
                    if lines[j].strip() and not lines[j].startswith(' '):
                        break
                    project_details.append(lines[j].strip())
                
                if len(project_details) > 1:
                    projects.append(' '.join(project_details))
        
        return projects
    
    def _extract_languages(self, text: str) -> List[str]:
        """Extract spoken languages"""
        language_keywords = [
            'english', 'spanish', 'french', 'german', 'chinese', 'japanese',
            'korean', 'russian', 'arabic', 'portuguese', 'italian', 'hindi'
        ]
        
        languages = []
        text_lower = text.lower()
        
        for lang in language_keywords:
            if lang in text_lower:
                languages.append(lang.title())
        
        return languages
    
    def _calculate_total_experience(self, text: str) -> float:
        """Calculate total years of experience"""
        total_years = 0.0
        
        # Find all year mentions
        year_patterns = [
            r'(\d+)\s*(?:years?|yrs?)',
            r'(\d+)\+?\s*(?:years?|yrs?)',
            r'(\d+)\s*(?:years?|yrs?)\s*(?:and\s*)?(\d+)\s*(?:months?|mos?)'
        ]
        
        for pattern in year_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                if isinstance(match, tuple):
                    years = float(match[0])
                    months = float(match[1]) if len(match) > 1 else 0
                    total_years = max(total_years, years + months/12)
                else:
                    total_years = max(total_years, float(match))
        
        # Extract from date ranges
        date_range_pattern = r'(\d{4})\s*-\s*(\d{4})'
        matches = re.findall(date_range_pattern, text)
        for start, end in matches:
            years = int(end) - int(start)
            total_years = max(total_years, years)
        
        return total_years
    
    def _determine_experience_level(self, text: str) -> str:
        """Determine experience level from text"""
        text_lower = text.lower()
        
        # Count indicators for each level
        level_scores = {'senior': 0, 'mid': 0, 'junior': 0}
        
        for level, indicators in self.experience_indicators.items():
            for indicator in indicators:
                level_scores[level] += text_lower.count(indicator)
        
        # Determine level based on highest score
        if level_scores['senior'] > 0:
            return 'senior'
        elif level_scores['mid'] > 0:
            return 'mid'
        elif level_scores['junior'] > 0:
            return 'junior'
        else:
            # Base on years of experience
            years = self._calculate_total_experience(text)
            if years >= 7:
                return 'senior'
            elif years >= 3:
                return 'mid'
            else:
                return 'junior'
    
    def _determine_education_level(self, text: str) -> str:
        """Determine highest education level"""
        text_lower = text.lower()
        level_hierarchy = ['certificate', 'associate', 'bachelors', 'masters', 'phd']
        
        for level in reversed(level_hierarchy):
            keywords = self.education_levels[level]
            if any(keyword in text_lower for keyword in keywords):
                return level
        
        return 'none'
    
    def _validate_contact_info(self, text: str) -> Dict:
        """Validate quality of contact information"""
        validation = {
            'has_email': False,
            'has_phone': False,
            'has_linkedin': False,
            'has_github': False,
            'email_valid': False,
            'phone_valid': False,
            'completeness_score': 0.0
        }
        
        # Check for contact info
        email = self._extract_email_enhanced(text)
        phone = self._extract_phone_enhanced(text)
        linkedin = self._extract_linkedin(text)
        github = self._extract_github(text)
        
        validation['has_email'] = bool(email)
        validation['has_phone'] = bool(phone)
        validation['has_linkedin'] = bool(linkedin)
        validation['has_github'] = bool(github)
        
        validation['email_valid'] = self._validate_email(email) if email else False
        validation['phone_valid'] = bool(phone)  # Already validated in extraction
        
        # Calculate completeness score
        total_fields = 4
        filled_fields = sum([
            validation['has_email'],
            validation['has_phone'],
            validation['has_linkedin'],
            validation['has_github']
        ])
        
        validation['completeness_score'] = filled_fields / total_fields
        
        return validation
    
    def _calculate_resume_quality(self, text: str, doc: spacy.tokens.doc.Doc) -> float:
        """Calculate overall resume quality score"""
        quality_score = 0.0
        
        # Length check (should be substantial but not too long)
        word_count = len(text.split())
        if 300 <= word_count <= 800:
            quality_score += 0.2
        elif 200 <= word_count <= 1000:
            quality_score += 0.1
        
        # Structure check (has sections)
        sections = ['experience', 'education', 'skills']
        found_sections = sum(1 for section in sections if section in text.lower())
        quality_score += (found_sections / len(sections)) * 0.3
        
        # Contact information completeness
        contact_validation = self._validate_contact_info(text)
        quality_score += contact_validation['completeness_score'] * 0.2
        
        # Professional language (fewer informal words)
        informal_words = ['awesome', 'cool', 'stuff', 'things', 'got', 'did']
        informal_count = sum(1 for word in informal_words if word in text.lower())
        if informal_count == 0:
            quality_score += 0.1
        elif informal_count <= 2:
            quality_score += 0.05
        
        # Action verbs presence
        action_verbs = ['managed', 'developed', 'implemented', 'created', 'led', 'designed', 'achieved']
        action_verb_count = sum(1 for verb in action_verbs if verb in text.lower())
        if action_verb_count >= 5:
            quality_score += 0.1
        elif action_verb_count >= 3:
            quality_score += 0.05
        
        # Quantifiable achievements
        number_pattern = r'\b\d+%|\b\d+\s*(?:million|billion|thousand|k)|\$\d+'
        achievements = len(re.findall(number_pattern, text))
        if achievements >= 3:
            quality_score += 0.1
        elif achievements >= 1:
            quality_score += 0.05
        
        return min(quality_score, 1.0)
