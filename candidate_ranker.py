import re
from typing import Dict, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class CandidateRanker:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words='english',
            lowercase=True,
            max_features=1000
        )
        
        # Weight configuration for different factors
        self.weights = {
            'skill_match': 0.4,      # 40% weight for skill matching
            'experience': 0.25,      # 25% weight for experience relevance
            'education': 0.15,       # 15% weight for education
            'semantic_match': 0.2    # 20% weight for semantic similarity
        }
    
    def rank_candidate(self, resume_data: Dict, job_description: str, skill_match_result: Dict) -> Dict:
        """
        Rank a candidate based on multiple factors
        
        Args:
            resume_data: Parsed resume information
            job_description: Job description text
            skill_match_result: Skill matching results
            
        Returns:
            Dictionary containing ranking results and recommendation
        """
        
        # Calculate individual scores
        skill_score = skill_match_result.get('match_score', 0)
        experience_score = self._calculate_experience_score(resume_data, job_description)
        education_score = self._calculate_education_score(resume_data, job_description)
        semantic_score = self._calculate_semantic_similarity(resume_data['raw_text'], job_description)
        
        # Calculate weighted overall score
        overall_score = (
            skill_score * self.weights['skill_match'] +
            experience_score * self.weights['experience'] +
            education_score * self.weights['education'] +
            semantic_score * self.weights['semantic_match']
        )
        
        # Generate recommendation
        recommendation = self._generate_recommendation(overall_score, skill_match_result)
        
        # Calculate confidence level
        confidence = self._calculate_confidence(resume_data, skill_match_result)
        
        return {
            'overall_score': round(overall_score, 2),
            'component_scores': {
                'skill_match': round(skill_score, 2),
                'experience': round(experience_score, 2),
                'education': round(education_score, 2),
                'semantic_match': round(semantic_score, 2)
            },
            'recommendation': recommendation,
            'confidence_level': confidence,
            'ranking_factors': self._get_ranking_factors(resume_data, skill_match_result)
        }
    
    def _calculate_experience_score(self, resume_data: Dict, job_description: str) -> float:
        """Calculate experience relevance score"""
        experience_text = resume_data.get('experience', '').lower()
        job_desc_lower = job_description.lower()
        
        # Extract years of experience
        years_experience = self._extract_years_of_experience(experience_text)
        
        # Extract experience keywords from job description
        experience_keywords = self._extract_experience_keywords(job_desc_lower)
        
        # Count matching keywords
        matches = sum(1 for keyword in experience_keywords if keyword in experience_text)
        
        # Base score from keyword matching
        keyword_score = (matches / len(experience_keywords) * 100) if experience_keywords else 50
        
        # Bonus for years of experience
        years_bonus = min(years_experience * 5, 25)  # Max 25 points for 5+ years
        
        return min(keyword_score + years_bonus, 100)
    
    def _calculate_education_score(self, resume_data: Dict, job_description: str) -> float:
        """Calculate education relevance score"""
        education_text = resume_data.get('education', '').lower()
        job_desc_lower = job_description.lower()
        
        # Education level scoring
        education_levels = {
            'phd': 100,
            'doctorate': 100,
            'master': 85,
            'ms': 85,
            'm.sc': 85,
            'bachelor': 70,
            'bs': 70,
            'b.sc': 70,
            'diploma': 50,
            'certificate': 40
        }
        
        # Find education level
        education_score = 30  # Base score
        for level, score in education_levels.items():
            if level in education_text:
                education_score = score
                break
        
        # Check for specific degree requirements in job description
        degree_requirements = self._extract_degree_requirements(job_desc_lower)
        if degree_requirements:
            for req_degree in degree_requirements:
                if req_degree in education_text:
                    education_score = min(education_score + 15, 100)
                    break
        
        return education_score
    
    def _calculate_semantic_similarity(self, resume_text: str, job_description: str) -> float:
        """Calculate semantic similarity between resume and job description"""
        if not resume_text or not job_description:
            return 0.0
        
        try:
            # Create TF-IDF vectors
            tfidf_matrix = self.vectorizer.fit_transform([resume_text, job_description])
            
            # Calculate cosine similarity
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            
            return similarity * 100  # Convert to percentage
            
        except Exception as e:
            print(f"Error calculating semantic similarity: {e}")
            return 50.0  # Return neutral score on error
    
    def _extract_years_of_experience(self, experience_text: str) -> int:
        """Extract years of experience from text"""
        # Look for patterns like "5 years", "10+ years", etc.
        patterns = [
            r'(\d+)\+?\s*years?',
            r'(\d+)\+?\s*yr',
            r'(\d+)\+?\s*year'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, experience_text)
            if match:
                return int(match.group(1))
        
        return 0
    
    def _extract_experience_keywords(self, job_description: str) -> List[str]:
        """Extract relevant experience keywords from job description"""
        # Common experience keywords
        experience_keywords = [
            'management', 'leadership', 'team lead', 'senior', 'junior',
            'developer', 'engineer', 'architect', 'analyst', 'consultant',
            'manager', 'director', 'coordinator', 'specialist', 'expert',
            'full stack', 'front end', 'back end', 'devops', 'agile',
            'scrum', 'project management', 'product management'
        ]
        
        found_keywords = []
        job_desc_lower = job_description.lower()
        
        for keyword in experience_keywords:
            if keyword in job_desc_lower:
                found_keywords.append(keyword)
        
        return found_keywords
    
    def _extract_degree_requirements(self, job_description: str) -> List[str]:
        """Extract degree requirements from job description"""
        degree_patterns = [
            r'bachelor\'?s?\s*degree',
            r'master\'?s?\s*degree',
            r'phd\s*degree',
            r'doctorate',
            r'bs\s*degree',
            r'ms\s*degree',
            r'b\.sc',
            r'm\.sc'
        ]
        
        found_degrees = []
        for pattern in degree_patterns:
            if re.search(pattern, job_description.lower()):
                found_degrees.append(pattern)
        
        return found_degrees
    
    def _generate_recommendation(self, overall_score: float, skill_match_result: Dict) -> str:
        """Generate recommendation based on scores"""
        skill_score = skill_match_result.get('match_score', 0)
        
        if overall_score >= 85 and skill_score >= 80:
            return "Strong Match - Highly Recommended"
        elif overall_score >= 70 and skill_score >= 60:
            return "Good Match - Recommended"
        elif overall_score >= 55 and skill_score >= 40:
            return "Potential Match - Consider"
        elif overall_score >= 40:
            return "Weak Match - Review with Caution"
        else:
            return "Poor Match - Not Recommended"
    
    def _calculate_confidence(self, resume_data: Dict, skill_match_result: Dict) -> str:
        """Calculate confidence level in the ranking"""
        factors = []
        
        # Check data completeness
        if resume_data.get('name') != 'Unknown':
            factors.append('name_identified')
        if resume_data.get('email'):
            factors.append('email_identified')
        if resume_data.get('skills'):
            factors.append('skills_extracted')
        if resume_data.get('experience'):
            factors.append('experience_extracted')
        
        # Check skill match quality
        if skill_match_result.get('matched_skills'):
            factors.append('skill_matches')
        
        confidence_score = len(factors) / 5  # 5 possible factors
        
        if confidence_score >= 0.8:
            return "High"
        elif confidence_score >= 0.6:
            return "Medium"
        else:
            return "Low"
    
    def _get_ranking_factors(self, resume_data: Dict, skill_match_result: Dict) -> Dict:
        """Get detailed ranking factors for transparency"""
        return {
            'skills_matched': len(skill_match_result.get('matched_skills', [])),
            'skills_missing': len(skill_match_result.get('missing_skills', [])),
            'total_skills_found': len(resume_data.get('skills', [])),
            'has_experience': bool(resume_data.get('experience')),
            'has_education': bool(resume_data.get('education')),
            'contact_info_complete': bool(resume_data.get('email') and resume_data.get('phone'))
        }
