from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from typing import List, Dict

class SkillMatcher:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words='english',
            lowercase=True
        )
    
    def match_skills(self, resume_skills: List[str], required_skills: List[str]) -> Dict:
        """
        Match resume skills against required skills and calculate match score
        
        Args:
            resume_skills: List of skills extracted from resume
            required_skills: List of required skills for the job
            
        Returns:
            Dictionary containing match results
        """
        # Clean and normalize skills
        resume_skills_clean = [self._normalize_skill(skill) for skill in resume_skills if skill.strip()]
        required_skills_clean = [self._normalize_skill(skill) for skill in required_skills if skill.strip()]
        
        if not required_skills_clean:
            return {
                'match_score': 0,
                'matched_skills': [],
                'missing_skills': [],
                'extra_skills': resume_skills_clean
            }
        
        # Find exact matches
        matched_skills = []
        missing_skills = []
        
        for req_skill in required_skills_clean:
            if self._find_skill_match(req_skill, resume_skills_clean):
                matched_skills.append(req_skill)
            else:
                missing_skills.append(req_skill)
        
        # Calculate match score
        match_score = (len(matched_skills) / len(required_skills_clean)) * 100 if required_skills_clean else 0
        
        # Find extra skills (skills in resume but not required)
        extra_skills = [skill for skill in resume_skills_clean 
                       if not any(self._find_skill_match(skill, required_skills_clean) 
                                for skill in [skill])]
        
        return {
            'match_score': round(match_score, 2),
            'matched_skills': matched_skills,
            'missing_skills': missing_skills,
            'extra_skills': extra_skills,
            'total_resume_skills': len(resume_skills_clean),
            'total_required_skills': len(required_skills_clean)
        }
    
    def _normalize_skill(self, skill: str) -> str:
        """Normalize skill name for better matching"""
        # Remove special characters and extra spaces
        skill = re.sub(r'[^\w\s]', '', skill.lower())
        skill = re.sub(r'\s+', ' ', skill).strip()
        
        # Common skill variations
        skill_variations = {
            'javascript': 'javascript',
            'js': 'javascript',
            'nodejs': 'node.js',
            'node js': 'node.js',
            'python': 'python',
            'py': 'python',
            'java': 'java',
            'c++': 'c++',
            'c#': 'c#',
            'csharp': 'c#',
            'sql': 'sql',
            'mysql': 'mysql',
            'postgresql': 'postgresql',
            'postgres': 'postgresql',
            'mongodb': 'mongodb',
            'mongo': 'mongodb',
            'aws': 'aws',
            'amazon web services': 'aws',
            'azure': 'azure',
            'docker': 'docker',
            'kubernetes': 'kubernetes',
            'k8s': 'kubernetes',
            'git': 'git',
            'github': 'git',
            'html': 'html',
            'css': 'css',
            'react': 'react',
            'reactjs': 'react',
            'angular': 'angular',
            'vue': 'vue',
            'vuejs': 'vue',
            'typescript': 'typescript',
            'ts': 'typescript'
        }
        
        return skill_variations.get(skill, skill)
    
    def _find_skill_match(self, required_skill: str, resume_skills: List[str]) -> bool:
        """Check if required skill matches any resume skill"""
        for resume_skill in resume_skills:
            # Exact match
            if required_skill == resume_skill:
                return True
            
            # Partial match (for multi-word skills)
            if required_skill in resume_skill or resume_skill in required_skill:
                return True
            
            # Check for common abbreviations and variations
            if self._are_skill_variants(required_skill, resume_skill):
                return True
        
        return False
    
    def _are_skill_variants(self, skill1: str, skill2: str) -> bool:
        """Check if two skills are variants of each other"""
        # Common skill variants
        variants = {
            'javascript': ['js', 'javascript', 'ecmascript'],
            'node.js': ['nodejs', 'node js', 'node'],
            'python': ['python', 'py'],
            'c#': ['c#', 'csharp', 'c sharp'],
            'c++': ['c++', 'cplusplus', 'c plus plus'],
            'postgresql': ['postgresql', 'postgres', 'psql'],
            'mongodb': ['mongodb', 'mongo'],
            'aws': ['aws', 'amazon web services', 'amazon'],
            'kubernetes': ['kubernetes', 'k8s', 'kube'],
            'typescript': ['typescript', 'ts'],
            'react': ['react', 'reactjs', 'react.js']
        }
        
        for canonical, variant_list in variants.items():
            if skill1 in variant_list and skill2 in variant_list:
                return True
        
        return False
    
    def calculate_semantic_similarity(self, resume_skills: List[str], required_skills: List[str]) -> float:
        """
        Calculate semantic similarity between skill sets using TF-IDF
        This can catch skills that are conceptually similar but not exact matches
        """
        if not resume_skills or not required_skills:
            return 0.0
        
        # Join skills into text documents
        resume_text = ' '.join(resume_skills)
        required_text = ' '.join(required_skills)
        
        try:
            # Create TF-IDF vectors
            tfidf_matrix = self.vectorizer.fit_transform([resume_text, required_text])
            
            # Calculate cosine similarity
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            
            return similarity * 100  # Convert to percentage
            
        except Exception as e:
            print(f"Error calculating semantic similarity: {e}")
            return 0.0
