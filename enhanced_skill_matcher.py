from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation
import re
from typing import List, Dict, Tuple
import numpy as np
from collections import defaultdict

class EnhancedSkillMatcher:
    def __init__(self):
        # Enhanced vectorizer with better parameters
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            stop_words='english',
            lowercase=True,
            max_features=2000,
            min_df=1,
            max_df=0.9,
            sublinear_tf=True
        )
        
        # Skill similarity mappings
        self.skill_synonyms = {
            'javascript': ['js', 'javascript', 'ecmascript', 'es6', 'es5'],
            'python': ['python', 'py', 'python3', 'python 3'],
            'java': ['java', 'j2ee', 'jse', 'jdk'],
            'c++': ['c++', 'cplusplus', 'c plus plus', 'cpp'],
            'c#': ['c#', 'csharp', 'c sharp', '.net'],
            'sql': ['sql', 'mysql', 'postgresql', 'sqlite', 't-sql', 'pl/sql'],
            'react': ['react', 'reactjs', 'react.js', 'react native'],
            'angular': ['angular', 'angularjs', 'angular.js', 'angular 2', 'angular 4'],
            'node.js': ['node', 'nodejs', 'node.js'],
            'aws': ['aws', 'amazon web services', 'amazon aws', 'ec2', 's3'],
            'docker': ['docker', 'dockerize', 'containerization'],
            'kubernetes': ['kubernetes', 'k8s', 'kube'],
            'machine learning': ['machine learning', 'ml', 'ai', 'artificial intelligence'],
            'data science': ['data science', 'ds', 'analytics', 'data analysis'],
            'devops': ['devops', 'development operations', 'ci/cd', 'cicd'],
            'git': ['git', 'github', 'gitlab', 'version control'],
            'html': ['html', 'html5', 'hypertext markup language'],
            'css': ['css', 'css3', 'cascading style sheets'],
            'typescript': ['typescript', 'ts', 'tslang']
        }
        
        # Skill hierarchy for partial matching
        self.skill_hierarchy = {
            'web_development': ['html', 'css', 'javascript', 'react', 'angular', 'vue'],
            'backend_development': ['python', 'java', 'node.js', 'sql', 'nosql'],
            'mobile_development': ['react native', 'flutter', 'swift', 'kotlin'],
            'data_science': ['python', 'r', 'machine learning', 'data analysis', 'statistics'],
            'cloud_computing': ['aws', 'azure', 'gcp', 'docker', 'kubernetes'],
            'devops': ['docker', 'kubernetes', 'jenkins', 'ci/cd', 'terraform']
        }
        
        # Experience level requirements
        self.experience_requirements = {
            'junior': 0.6,    # 60% of skills required
            'mid': 0.75,      # 75% of skills required
            'senior': 0.85,   # 85% of skills required
            'lead': 0.9       # 90% of skills required
        }
    
    def match_skills_enhanced(self, resume_skills: List[str], required_skills: List[str], 
                             experience_level: str = 'mid') -> Dict:
        """
        Enhanced skill matching with semantic analysis and confidence scoring
        """
        if not required_skills:
            return {
                'match_score': 0,
                'matched_skills': [],
                'missing_skills': [],
                'partial_matches': [],
                'extra_skills': resume_skills,
                'confidence_scores': {},
                'category_scores': {},
                'semantic_similarity': 0,
                'overall_confidence': 0,
                'recommendation_strength': 'none'
            }
        
        # Normalize and clean skills
        resume_skills_clean = [self._normalize_skill(skill) for skill in resume_skills if skill.strip()]
        required_skills_clean = [self._normalize_skill(skill) for skill in required_skills if skill.strip()]
        
        # Enhanced matching with multiple strategies
        matching_results = self._perform_enhanced_matching(resume_skills_clean, required_skills_clean)
        
        # Calculate semantic similarity
        semantic_similarity = self._calculate_semantic_similarity(resume_skills_clean, required_skills_clean)
        
        # Category-based scoring
        category_scores = self._calculate_category_scores(matching_results, required_skills_clean)
        
        # Overall confidence calculation
        overall_confidence = self._calculate_overall_confidence(matching_results, semantic_similarity)
        
        # Determine recommendation strength
        recommendation_strength = self._determine_recommendation_strength(
            matching_results['match_score'], overall_confidence, experience_level
        )
        
        return {
            'match_score': round(matching_results['match_score'], 2),
            'matched_skills': matching_results['matched_skills'],
            'missing_skills': matching_results['missing_skills'],
            'partial_matches': matching_results['partial_matches'],
            'extra_skills': matching_results['extra_skills'],
            'confidence_scores': matching_results['confidence_scores'],
            'category_scores': category_scores,
            'semantic_similarity': round(semantic_similarity, 2),
            'overall_confidence': round(overall_confidence, 2),
            'recommendation_strength': recommendation_strength,
            'skill_gaps': self._identify_skill_gaps(matching_results),
            'strengths': self._identify_strengths(matching_results)
        }
    
    def _perform_enhanced_matching(self, resume_skills: List[str], required_skills: List[str]) -> Dict:
        """Perform enhanced skill matching with multiple strategies"""
        results = {
            'matched_skills': [],
            'missing_skills': [],
            'partial_matches': [],
            'extra_skills': [],
            'confidence_scores': {},
            'match_score': 0
        }
        
        # Exact matches
        exact_matches = set(resume_skills) & set(required_skills)
        results['matched_skills'] = list(exact_matches)
        
        # Synonym matches
        synonym_matches = self._find_synonym_matches(resume_skills, required_skills)
        for skill, matched_skill in synonym_matches:
            if skill not in results['matched_skills']:
                results['matched_skills'].append(skill)
                results['confidence_scores'][skill] = 0.8
        
        # Partial matches
        partial_matches = self._find_partial_matches(resume_skills, required_skills)
        results['partial_matches'] = partial_matches
        
        # Missing skills
        all_matched = set(results['matched_skills'] + [match[0] for match in partial_matches])
        results['missing_skills'] = [skill for skill in required_skills if skill not in all_matched]
        
        # Extra skills (skills in resume but not required)
        results['extra_skills'] = [skill for skill in resume_skills if skill not in required_skills]
        
        # Calculate match score with weighting
        total_weight = 0
        achieved_weight = 0
        
        for skill in required_skills:
            if skill in results['matched_skills']:
                achieved_weight += 1.0
                total_weight += 1.0
            elif any(partial[0] == skill for partial in partial_matches):
                achieved_weight += 0.5
                total_weight += 1.0
            else:
                total_weight += 1.0
        
        results['match_score'] = (achieved_weight / total_weight) * 100 if total_weight > 0 else 0
        
        return results
    
    def _find_synonym_matches(self, resume_skills: List[str], required_skills: List[str]) -> List[Tuple[str, str]]:
        """Find matches using skill synonyms"""
        matches = []
        
        for req_skill in required_skills:
            for resume_skill in resume_skills:
                # Check if they're synonyms
                if self._are_synonyms(req_skill, resume_skill):
                    matches.append((req_skill, resume_skill))
                    break
        
        return matches
    
    def _find_partial_matches(self, resume_skills: List[str], required_skills: List[str]) -> List[Tuple[str, str, float]]:
        """Find partial matches with confidence scores"""
        partial_matches = []
        
        for req_skill in required_skills:
            best_match = None
            best_score = 0
            
            for resume_skill in resume_skills:
                # Calculate partial match score
                score = self._calculate_partial_match_score(req_skill, resume_skill)
                if score > 0.5 and score > best_score:
                    best_match = (req_skill, resume_skill, score)
                    best_score = score
            
            if best_match:
                partial_matches.append(best_match)
        
        return partial_matches
    
    def _calculate_partial_match_score(self, skill1: str, skill2: str) -> float:
        """Calculate partial match score between two skills"""
        skill1_lower = skill1.lower()
        skill2_lower = skill2.lower()
        
        # Exact match
        if skill1_lower == skill2_lower:
            return 1.0
        
        # One contains the other
        if skill1_lower in skill2_lower or skill2_lower in skill1_lower:
            return 0.8
        
        # Shared words
        words1 = set(skill1_lower.split())
        words2 = set(skill2_lower.split())
        shared_words = words1 & words2
        
        if shared_words:
            jaccard_similarity = len(shared_words) / (len(words1 | words2))
            return jaccard_similarity * 0.7
        
        # Same first letter pattern (for abbreviations)
        if len(skill1) > 1 and len(skill2) > 1:
            if skill1[0].lower() == skill2[0].lower():
                return 0.3
        
        return 0.0
    
    def _are_synonyms(self, skill1: str, skill2: str) -> bool:
        """Check if two skills are synonyms"""
        skill1_lower = skill1.lower()
        skill2_lower = skill2.lower()
        
        for canonical, synonyms in self.skill_synonyms.items():
            if skill1_lower in synonyms and skill2_lower in synonyms:
                return True
        
        return False
    
    def _calculate_semantic_similarity(self, resume_skills: List[str], required_skills: List[str]) -> float:
        """Calculate semantic similarity using TF-IDF and cosine similarity"""
        if not resume_skills or not required_skills:
            return 0.0
        
        try:
            # Create skill documents
            resume_doc = ' '.join(resume_skills)
            required_doc = ' '.join(required_skills)
            
            # Vectorize
            tfidf_matrix = self.vectorizer.fit_transform([resume_doc, required_doc])
            
            # Calculate cosine similarity
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            
            # Convert to percentage
            return similarity * 100
            
        except Exception as e:
            print(f"Error calculating semantic similarity: {e}")
            return 0.0
    
    def _calculate_category_scores(self, matching_results: Dict, required_skills: List[str]) -> Dict:
        """Calculate scores for different skill categories"""
        category_scores = {}
        
        for category, category_skills in self.skill_hierarchy.items():
            category_required = [skill for skill in required_skills if skill in category_skills]
            category_matched = [skill for skill in matching_results['matched_skills'] if skill in category_skills]
            
            if category_required:
                score = (len(category_matched) / len(category_required)) * 100
                category_scores[category] = round(score, 2)
            else:
                category_scores[category] = 0
        
        return category_scores
    
    def _calculate_overall_confidence(self, matching_results: Dict, semantic_similarity: float) -> float:
        """Calculate overall confidence in the matching results"""
        confidence_factors = []
        
        # Factor 1: Match score confidence
        match_score = matching_results['match_score']
        if match_score >= 80:
            confidence_factors.append(0.9)
        elif match_score >= 60:
            confidence_factors.append(0.7)
        elif match_score >= 40:
            confidence_factors.append(0.5)
        else:
            confidence_factors.append(0.3)
        
        # Factor 2: Semantic similarity
        if semantic_similarity >= 70:
            confidence_factors.append(0.8)
        elif semantic_similarity >= 50:
            confidence_factors.append(0.6)
        elif semantic_similarity >= 30:
            confidence_factors.append(0.4)
        else:
            confidence_factors.append(0.2)
        
        # Factor 3: Number of matches
        total_matches = len(matching_results['matched_skills']) + len(matching_results['partial_matches'])
        if total_matches >= 5:
            confidence_factors.append(0.8)
        elif total_matches >= 3:
            confidence_factors.append(0.6)
        elif total_matches >= 1:
            confidence_factors.append(0.4)
        else:
            confidence_factors.append(0.2)
        
        # Factor 4: Balance of matches vs missing
        total_required = len(matching_results['matched_skills']) + len(matching_results['missing_skills'])
        if total_required > 0:
            match_ratio = len(matching_results['matched_skills']) / total_required
            confidence_factors.append(match_ratio)
        
        # Calculate weighted average
        return sum(confidence_factors) / len(confidence_factors) * 100
    
    def _determine_recommendation_strength(self, match_score: float, confidence: float, experience_level: str) -> str:
        """Determine recommendation strength based on multiple factors"""
        required_score = self.experience_requirements.get(experience_level, 0.75) * 100
        
        if match_score >= required_score and confidence >= 70:
            return 'strong'
        elif match_score >= required_score * 0.9 and confidence >= 60:
            return 'good'
        elif match_score >= required_score * 0.8 and confidence >= 50:
            return 'moderate'
        elif match_score >= required_score * 0.6:
            return 'weak'
        else:
            return 'poor'
    
    def _identify_skill_gaps(self, matching_results: Dict) -> List[Dict]:
        """Identify and categorize skill gaps"""
        gaps = []
        
        for missing_skill in matching_results['missing_skills']:
            gap_info = {
                'skill': missing_skill,
                'priority': self._determine_skill_priority(missing_skill),
                'alternatives': self._find_alternative_skills(missing_skill)
            }
            gaps.append(gap_info)
        
        return gaps
    
    def _identify_strengths(self, matching_results: Dict) -> List[Dict]:
        """Identify and categorize candidate strengths"""
        strengths = []
        
        for matched_skill in matching_results['matched_skills']:
            strength_info = {
                'skill': matched_skill,
                'category': self._categorize_skill(matched_skill),
                'relevance': self._determine_skill_relevance(matched_skill)
            }
            strengths.append(strength_info)
        
        return strengths
    
    def _determine_skill_priority(self, skill: str) -> str:
        """Determine priority level of a missing skill"""
        # High priority skills
        high_priority = ['python', 'java', 'javascript', 'aws', 'sql', 'react']
        if skill.lower() in high_priority:
            return 'high'
        
        # Medium priority skills
        medium_priority = ['docker', 'kubernetes', 'node.js', 'angular', 'vue']
        if skill.lower() in medium_priority:
            return 'medium'
        
        return 'low'
    
    def _find_alternative_skills(self, missing_skill: str) -> List[str]:
        """Find alternative or related skills for a missing skill"""
        alternatives = []
        
        for category, skills in self.skill_hierarchy.items():
            if missing_skill in skills:
                alternatives.extend([skill for skill in skills if skill != missing_skill])
        
        return alternatives[:3]  # Return top 3 alternatives
    
    def _categorize_skill(self, skill: str) -> str:
        """Categorize a skill into a domain"""
        for category, skills in self.skill_hierarchy.items():
            if skill in skills:
                return category.replace('_', ' ').title()
        
        return 'General'
    
    def _determine_skill_relevance(self, skill: str) -> str:
        """Determine relevance level of a skill"""
        high_relevance = ['python', 'java', 'javascript', 'aws', 'react', 'node.js', 'sql']
        if skill.lower() in high_relevance:
            return 'high'
        
        medium_relevance = ['docker', 'kubernetes', 'angular', 'vue', 'typescript', 'mongodb']
        if skill.lower() in medium_relevance:
            return 'medium'
        
        return 'standard'
    
    def _normalize_skill(self, skill: str) -> str:
        """Normalize skill name for better matching"""
        if not skill:
            return ""
        
        # Remove special characters and extra spaces
        skill = re.sub(r'[^\w\s]', '', skill.lower())
        skill = re.sub(r'\s+', ' ', skill).strip()
        
        # Map common variations
        skill_mapping = {
            'js': 'javascript',
            'nodejs': 'node.js',
            'node js': 'node.js',
            'py': 'python',
            'csharp': 'c#',
            'cplusplus': 'c++',
            'postgres': 'postgresql',
            'mongo': 'mongodb',
            'amazon web services': 'aws',
            'k8s': 'kubernetes',
            'ts': 'typescript',
            'ml': 'machine learning',
            'ai': 'artificial intelligence',
            'ds': 'data science',
            'ui': 'user interface',
            'ux': 'user experience'
        }
        
        return skill_mapping.get(skill, skill)
