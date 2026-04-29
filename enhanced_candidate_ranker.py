import re
from typing import Dict, List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import numpy as np

class EnhancedCandidateRanker:
    def __init__(self):
        # Enhanced vectorizer with better parameters
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            stop_words='english',
            lowercase=True,
            max_features=1500,
            min_df=1,
            max_df=0.8,
            sublinear_tf=True
        )
        
        # Enhanced weight configuration with experience level adjustments
        self.base_weights = {
            'skill_match': 0.35,      # 35% weight for skill matching
            'experience': 0.30,      # 30% weight for experience relevance
            'education': 0.15,       # 15% weight for education
            'semantic_match': 0.20    # 20% weight for semantic similarity
        }
        
        # Experience level weight adjustments
        self.experience_adjustments = {
            'junior': {
                'skill_match': 0.40,  # Focus more on skills for junior roles
                'experience': 0.20,
                'education': 0.25,   # Education more important for entry-level
                'semantic_match': 0.15
            },
            'mid': {
                'skill_match': 0.35,  # Balanced approach
                'experience': 0.30,
                'education': 0.15,
                'semantic_match': 0.20
            },
            'senior': {
                'skill_match': 0.30,  # Experience becomes more important
                'experience': 0.40,
                'education': 0.10,
                'semantic_match': 0.20
            },
            'lead': {
                'skill_match': 0.25,  # Leadership and experience key
                'experience': 0.45,
                'education': 0.10,
                'semantic_match': 0.20
            }
        }
        
        # Industry-specific skill weights
        self.industry_weights = {
            'technology': {
                'programming': 1.2,
                'cloud': 1.1,
                'devops': 1.0,
                'data_science': 1.1
            },
            'finance': {
                'data_science': 1.3,
                'business': 1.2,
                'programming': 0.9
            },
            'healthcare': {
                'data_science': 1.2,
                'business': 1.0,
                'programming': 0.8
            }
        }
    
    def rank_candidate_enhanced(self, resume_data: Dict, job_description: str, 
                               skill_match_result: Dict, job_level: str = 'mid',
                               industry: str = 'technology') -> Dict:
        """
        Enhanced candidate ranking with sophisticated scoring and validation
        """
        
        # Get experience-level specific weights
        weights = self.experience_adjustments.get(job_level, self.base_weights)
        
        # Calculate individual component scores
        scores = {
            'skill_match': self._calculate_enhanced_skill_score(resume_data, skill_match_result, industry),
            'experience': self._calculate_enhanced_experience_score(resume_data, job_description, job_level),
            'education': self._calculate_enhanced_education_score(resume_data, job_description, job_level),
            'semantic_match': self._calculate_enhanced_semantic_score(resume_data, job_description)
        }
        
        # Apply industry-specific adjustments
        scores = self._apply_industry_adjustments(scores, industry)
        
        # Calculate weighted overall score
        overall_score = sum(scores[component] * weights[component] for component in scores)
        
        # Calculate quality and confidence metrics
        quality_metrics = self._calculate_quality_metrics(resume_data, skill_match_result)
        confidence_score = self._calculate_confidence_score(resume_data, scores, quality_metrics)
        
        # Generate detailed recommendation
        recommendation = self._generate_enhanced_recommendation(
            overall_score, scores, quality_metrics, confidence_score, job_level
        )
        
        # Identify strengths and weaknesses
        analysis = self._perform_detailed_analysis(resume_data, skill_match_result, scores)
        
        # Calculate interview readiness
        interview_readiness = self._calculate_interview_readiness(
            overall_score, confidence_score, quality_metrics
        )
        
        return {
            'overall_score': round(overall_score, 2),
            'component_scores': {k: round(v, 2) for k, v in scores.items()},
            'weights_used': weights,
            'quality_metrics': quality_metrics,
            'confidence_score': round(confidence_score, 2),
            'recommendation': recommendation,
            'analysis': analysis,
            'interview_readiness': interview_readiness,
            'ranking_factors': self._get_enhanced_ranking_factors(resume_data, skill_match_result),
            'benchmark_comparison': self._benchmark_candidate(scores, job_level)
        }
    
    def _calculate_enhanced_skill_score(self, resume_data: Dict, skill_match_result: Dict, industry: str) -> float:
        """Calculate enhanced skill score with industry weighting"""
        base_score = skill_match_result.get('match_score', 0)
        
        # Apply industry-specific weights
        industry_weight = self.industry_weights.get(industry, {})
        category_scores = skill_match_result.get('category_scores', {})
        
        weighted_score = 0
        total_weight = 0
        
        for category, score in category_scores.items():
            weight = industry_weight.get(category, 1.0)
            weighted_score += score * weight
            total_weight += weight
        
        if total_weight > 0:
            industry_adjusted_score = weighted_score / total_weight
        else:
            industry_adjusted_score = base_score
        
        # Consider confidence in skill matching
        confidence = skill_match_result.get('overall_confidence', 50)
        final_score = (industry_adjusted_score * 0.7) + (confidence * 0.3)
        
        return min(final_score, 100)
    
    def _calculate_enhanced_experience_score(self, resume_data: Dict, job_description: str, job_level: str) -> float:
        """Calculate enhanced experience score with level-specific expectations"""
        experience_info = resume_data.get('experience', {})
        years_experience = resume_data.get('years_experience', 0)
        candidate_level = resume_data.get('experience_level', 'junior')
        
        # Base score from years of experience
        expected_years = {
            'junior': (0, 2),
            'mid': (2, 5),
            'senior': (5, 10),
            'lead': (7, 15)
        }
        
        min_expected, max_expected = expected_years.get(job_level, (2, 5))
        
        if years_experience >= max_expected:
            years_score = 100
        elif years_experience >= min_expected:
            # Linear scaling within expected range
            years_score = 50 + ((years_experience - min_expected) / (max_expected - min_expected)) * 50
        else:
            # Penalty for insufficient experience
            years_score = (years_experience / min_expected) * 50
        
        # Relevance scoring
        experience_text = experience_info.get('text_summary', '').lower()
        job_desc_lower = job_description.lower()
        
        # Extract relevant experience keywords
        relevance_keywords = self._extract_experience_keywords(job_desc_lower)
        matched_keywords = sum(1 for keyword in relevance_keywords if keyword in experience_text)
        
        if relevance_keywords:
            relevance_score = (matched_keywords / len(relevance_keywords)) * 100
        else:
            relevance_score = 50  # Neutral score if no keywords found
        
        # Level alignment bonus
        level_alignment = self._calculate_level_alignment(candidate_level, job_level)
        
        # Company prestige bonus (if available)
        prestige_bonus = self._calculate_company_prestige(experience_info.get('companies', []))
        
        # Combine all experience factors
        final_score = (
            years_score * 0.4 +
            relevance_score * 0.3 +
            level_alignment * 0.2 +
            prestige_bonus * 0.1
        )
        
        return min(final_score, 100)
    
    def _calculate_enhanced_education_score(self, resume_data: Dict, job_description: str, job_level: str) -> float:
        """Calculate enhanced education score with level-specific requirements"""
        education_info = resume_data.get('education', {})
        highest_level = education_info.get('highest_level', 'none')
        gpa_list = education_info.get('gpa', [])
        
        # Education level scoring
        level_scores = {
            'phd': 100,
            'masters': 85,
            'bachelors': 70,
            'associate': 55,
            'certificate': 40,
            'none': 20
        }
        
        base_score = level_scores.get(highest_level, 20)
        
        # GPA bonus (if available)
        gpa_bonus = 0
        if gpa_list:
            try:
                avg_gpa = sum(float(gpa) for gpa in gpa_list) / len(gpa_list)
                if avg_gpa >= 3.7:
                    gpa_bonus = 15
                elif avg_gpa >= 3.3:
                    gpa_bonus = 10
                elif avg_gpa >= 3.0:
                    gpa_bonus = 5
            except (ValueError, TypeError):
                pass
        
        # Institution prestige (simplified)
        institutions = education_info.get('institutions', [])
        prestige_bonus = self._calculate_education_prestige(institutions)
        
        # Recent graduation bonus (for junior roles)
        recency_bonus = 0
        if job_level == 'junior':
            graduation_years = education_info.get('graduation_years', [])
            if graduation_years:
                try:
                    latest_year = max(int(year) for year in graduation_years)
                    current_year = 2024
                    years_since_graduation = current_year - latest_year
                    if years_since_graduation <= 2:
                        recency_bonus = 10
                    elif years_since_graduation <= 5:
                        recency_bonus = 5
                except (ValueError, TypeError):
                    pass
        
        # Degree relevance to job
        relevance_bonus = self._calculate_education_relevance(education_info, job_description)
        
        final_score = (
            base_score * 0.6 +
            gpa_bonus * 0.1 +
            prestige_bonus * 0.1 +
            recency_bonus * 0.1 +
            relevance_bonus * 0.1
        )
        
        return min(final_score, 100)
    
    def _calculate_enhanced_semantic_score(self, resume_data: Dict, job_description: str) -> float:
        """Calculate enhanced semantic similarity score"""
        resume_text = resume_data.get('raw_text', '')
        
        if not resume_text or not job_description:
            return 0.0
        
        try:
            # Create TF-IDF vectors
            tfidf_matrix = self.vectorizer.fit_transform([resume_text, job_description])
            
            # Calculate cosine similarity
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            
            # Convert to percentage
            base_score = similarity * 100
            
            # Quality adjustments
            text_quality = resume_data.get('resume_quality_score', 0.5)
            
            # Keyword density bonus
            keyword_bonus = self._calculate_keyword_density(resume_text, job_description)
            
            # Structure bonus
            structure_bonus = self._calculate_structure_bonus(resume_text)
            
            final_score = (
                base_score * 0.6 +
                text_quality * 100 * 0.2 +
                keyword_bonus * 0.1 +
                structure_bonus * 0.1
            )
            
            return min(final_score, 100)
            
        except Exception as e:
            print(f"Error calculating semantic similarity: {e}")
            return 50.0
    
    def _apply_industry_adjustments(self, scores: Dict, industry: str) -> Dict:
        """Apply industry-specific adjustments to scores"""
        adjusted_scores = scores.copy()
        
        # Industry-specific adjustments would go here
        # For now, return original scores
        return adjusted_scores
    
    def _calculate_quality_metrics(self, resume_data: Dict, skill_match_result: Dict) -> Dict:
        """Calculate various quality metrics"""
        contact_quality = resume_data.get('contact_info_quality', {})
        resume_quality = resume_data.get('resume_quality_score', 0)
        
        return {
            'completeness_score': contact_quality.get('completeness_score', 0) * 100,
            'resume_quality_score': resume_quality * 100,
            'skill_confidence': skill_match_result.get('overall_confidence', 0),
            'data_richness': self._calculate_data_richness(resume_data),
            'professionalism_score': self._calculate_professionalism_score(resume_data)
        }
    
    def _calculate_confidence_score(self, resume_data: Dict, scores: Dict, quality_metrics: Dict) -> float:
        """Calculate overall confidence in the ranking"""
        confidence_factors = []
        
        # Factor 1: Data completeness
        completeness = quality_metrics.get('completeness_score', 0)
        confidence_factors.append(completeness)
        
        # Factor 2: Score consistency
        score_values = list(scores.values())
        if score_values:
            score_std = np.std(score_values)
            # Lower standard deviation means more consistent scoring
            consistency_score = max(0, 100 - (score_std * 2))
            confidence_factors.append(consistency_score)
        
        # Factor 3: Resume quality
        resume_quality = quality_metrics.get('resume_quality_score', 0)
        confidence_factors.append(resume_quality)
        
        # Factor 4: Skill matching confidence
        skill_confidence = quality_metrics.get('skill_confidence', 0)
        confidence_factors.append(skill_confidence)
        
        # Factor 5: Data richness
        data_richness = quality_metrics.get('data_richness', 0)
        confidence_factors.append(data_richness)
        
        # Calculate weighted average
        return sum(confidence_factors) / len(confidence_factors)
    
    def _generate_enhanced_recommendation(self, overall_score: float, scores: Dict, 
                                         quality_metrics: Dict, confidence: float, job_level: str) -> Dict:
        """Generate enhanced recommendation with detailed reasoning"""
        
        # Determine recommendation category
        if overall_score >= 85 and confidence >= 75:
            category = "Strong Match - Highly Recommended"
            priority = "High"
            action = "Immediate Interview"
        elif overall_score >= 75 and confidence >= 65:
            category = "Good Match - Recommended"
            priority = "Medium"
            action = "Schedule Interview"
        elif overall_score >= 65 and confidence >= 55:
            category = "Potential Match - Consider"
            priority = "Medium"
            action = "Review Further"
        elif overall_score >= 50:
            category = "Weak Match - Review with Caution"
            priority = "Low"
            action = "Consider for Backup"
        else:
            category = "Poor Match - Not Recommended"
            priority = "Very Low"
            action = "Do Not Proceed"
        
        # Generate reasoning
        reasoning = self._generate_recommendation_reasoning(scores, quality_metrics, job_level)
        
        # Identify next steps
        next_steps = self._generate_next_steps(category, scores, quality_metrics)
        
        return {
            'category': category,
            'priority': priority,
            'action': action,
            'reasoning': reasoning,
            'next_steps': next_steps,
            'score_breakdown': {
                'overall': overall_score,
                'confidence': confidence,
                'strengths': self._identify_key_strengths(scores),
                'concerns': self._identify_key_concerns(scores, quality_metrics)
            }
        }
    
    def _perform_detailed_analysis(self, resume_data: Dict, skill_match_result: Dict, scores: Dict) -> Dict:
        """Perform detailed analysis of candidate profile"""
        return {
            'skill_analysis': {
                'total_skills': len(resume_data.get('skills', {}).get('all_skills', [])),
                'matched_skills': len(skill_match_result.get('matched_skills', [])),
                'skill_gaps': len(skill_match_result.get('missing_skills', [])),
                'unique_skills': len(skill_match_result.get('extra_skills', [])),
                'skill_diversity': self._calculate_skill_diversity(resume_data)
            },
            'experience_analysis': {
                'total_years': resume_data.get('years_experience', 0),
                'level': resume_data.get('experience_level', 'unknown'),
                'companies': len(resume_data.get('experience', {}).get('companies', [])),
                'relevance': scores.get('experience', 0)
            },
            'education_analysis': {
                'highest_level': resume_data.get('education', {}).get('highest_level', 'none'),
                'institutions': len(resume_data.get('education', {}).get('institutions', [])),
                'relevance': scores.get('education', 0)
            },
            'potential_indicators': self._identify_potential_indicators(resume_data, skill_match_result)
        }
    
    def _calculate_interview_readiness(self, overall_score: float, confidence: float, quality_metrics: Dict) -> Dict:
        """Calculate interview readiness assessment"""
        readiness_score = (overall_score * 0.6) + (confidence * 0.4)
        
        if readiness_score >= 80:
            readiness_level = "High Ready"
            preparation_needed = "Minimal"
        elif readiness_score >= 65:
            readiness_level = "Ready"
            preparation_needed = "Standard"
        elif readiness_score >= 50:
            readiness_level = "Somewhat Ready"
            preparation_needed = "Moderate"
        else:
            readiness_level = "Not Ready"
            preparation_needed = "Extensive"
        
        return {
            'readiness_score': round(readiness_score, 2),
            'readiness_level': readiness_level,
            'preparation_needed': preparation_needed,
            'focus_areas': self._identify_interview_focus_areas(quality_metrics)
        }
    
    def _get_enhanced_ranking_factors(self, resume_data: Dict, skill_match_result: Dict) -> Dict:
        """Get detailed ranking factors for transparency"""
        return {
            'data_completeness': {
                'has_name': resume_data.get('name') != 'Unknown',
                'has_email': bool(resume_data.get('email')),
                'has_phone': bool(resume_data.get('phone')),
                'has_linkedin': bool(resume_data.get('linkedin')),
                'has_github': bool(resume_data.get('github'))
            },
            'skill_metrics': {
                'skills_extracted': len(resume_data.get('skills', {}).get('all_skills', [])),
                'skills_matched': len(skill_match_result.get('matched_skills', [])),
                'skills_missing': len(skill_match_result.get('missing_skills', [])),
                'match_confidence': skill_match_result.get('overall_confidence', 0)
            },
            'content_quality': {
                'resume_quality': resume_data.get('resume_quality_score', 0),
                'has_projects': bool(resume_data.get('projects')),
                'has_certifications': bool(resume_data.get('certifications')),
                'has_languages': bool(resume_data.get('languages'))
            }
        }
    
    def _benchmark_candidate(self, scores: Dict, job_level: str) -> Dict:
        """Benchmark candidate against typical expectations"""
        benchmarks = {
            'junior': {'skill_match': 60, 'experience': 40, 'education': 70, 'semantic_match': 50},
            'mid': {'skill_match': 75, 'experience': 65, 'education': 60, 'semantic_match': 65},
            'senior': {'skill_match': 85, 'experience': 80, 'education': 50, 'semantic_match': 75},
            'lead': {'skill_match': 80, 'experience': 90, 'education': 50, 'semantic_match': 70}
        }
        
        expected = benchmarks.get(job_level, benchmarks['mid'])
        
        return {
            'above_expectations': [k for k, v in scores.items() if v > expected[k]],
            'meets_expectations': [k for k, v in scores.items() if abs(v - expected[k]) <= 5],
            'below_expectations': [k for k, v in scores.items() if v < expected[k] - 5],
            'overall_comparison': sum(scores.values()) / len(scores) - sum(expected.values()) / len(expected)
        }
    
    # Helper methods for detailed calculations
    def _extract_experience_keywords(self, job_description: str) -> List[str]:
        """Extract experience-related keywords from job description"""
        keywords = [
            'management', 'leadership', 'team lead', 'senior', 'junior',
            'developer', 'engineer', 'architect', 'analyst', 'consultant',
            'manager', 'director', 'coordinator', 'specialist', 'expert',
            'full stack', 'front end', 'back end', 'devops', 'agile',
            'scrum', 'project management', 'product management'
        ]
        
        return [kw for kw in keywords if kw in job_description]
    
    def _calculate_level_alignment(self, candidate_level: str, job_level: str) -> float:
        """Calculate alignment between candidate level and job level"""
        level_hierarchy = ['junior', 'mid', 'senior', 'lead']
        
        try:
            candidate_idx = level_hierarchy.index(candidate_level)
            job_idx = level_hierarchy.index(job_level)
            
            diff = abs(candidate_idx - job_idx)
            
            if diff == 0:
                return 100
            elif diff == 1:
                return 75
            elif diff == 2:
                return 50
            else:
                return 25
        except ValueError:
            return 50
    
    def _calculate_company_prestige(self, companies: List[str]) -> float:
        """Calculate company prestige bonus (simplified)"""
        prestigious_companies = [
            'google', 'microsoft', 'amazon', 'apple', 'facebook', 'netflix',
            'tesla', 'ibm', 'oracle', 'salesforce', 'adobe', 'intel'
        ]
        
        score = 0
        for company in companies:
            if any(prestigious in company.lower() for prestigious in prestigious_companies):
                score += 25
        
        return min(score, 100)
    
    def _calculate_education_prestige(self, institutions: List[str]) -> float:
        """Calculate education institution prestige bonus (simplified)"""
        prestigious_institutions = [
            'mit', 'stanford', 'harvard', 'berkeley', 'carnegie mellon',
            'caltech', 'princeton', 'yale', 'columbia', 'cornell'
        ]
        
        score = 0
        for institution in institutions:
            if any(prestigious in institution.lower() for prestigious in prestigious_institutions):
                score += 30
        
        return min(score, 100)
    
    def _calculate_education_relevance(self, education_info: Dict, job_description: str) -> float:
        """Calculate relevance of education to job description"""
        education_text = education_info.get('text_summary', '').lower()
        job_desc_lower = job_description.lower()
        
        relevant_keywords = ['computer science', 'engineering', 'mathematics', 'statistics', 
                          'business', 'finance', 'data science', 'information technology']
        
        matches = sum(1 for keyword in relevant_keywords if keyword in education_text)
        return min((matches / len(relevant_keywords)) * 100, 100)
    
    def _calculate_keyword_density(self, resume_text: str, job_description: str) -> float:
        """Calculate keyword density bonus"""
        job_keywords = set(job_description.lower().split())
        resume_words = resume_text.lower().split()
        
        if not resume_words:
            return 0
        
        keyword_matches = sum(1 for word in resume_words if word in job_keywords)
        density = keyword_matches / len(resume_words)
        
        return min(density * 1000, 100)  # Scale to 0-100
    
    def _calculate_structure_bonus(self, resume_text: str) -> float:
        """Calculate bonus for resume structure"""
        sections = ['summary', 'experience', 'education', 'skills', 'projects']
        found_sections = sum(1 for section in sections if section in resume_text.lower())
        
        return (found_sections / len(sections)) * 100
    
    def _calculate_data_richness(self, resume_data: Dict) -> float:
        """Calculate data richness score"""
        fields = [
            resume_data.get('name') != 'Unknown',
            bool(resume_data.get('email')),
            bool(resume_data.get('phone')),
            bool(resume_data.get('linkedin')),
            bool(resume_data.get('github')),
            bool(resume_data.get('projects')),
            bool(resume_data.get('certifications')),
            bool(resume_data.get('languages'))
        ]
        
        return (sum(fields) / len(fields)) * 100
    
    def _calculate_professionalism_score(self, resume_data: Dict) -> float:
        """Calculate professionalism score"""
        score = 0
        
        # Contact information completeness
        contact_quality = resume_data.get('contact_info_quality', {})
        score += contact_quality.get('completeness_score', 0) * 50
        
        # Resume quality
        resume_quality = resume_data.get('resume_quality_score', 0)
        score += resume_quality * 50
        
        return min(score, 100)
    
    def _calculate_skill_diversity(self, resume_data: Dict) -> float:
        """Calculate skill diversity score"""
        skills_info = resume_data.get('skills', {})
        
        if not skills_info:
            return 0
        
        categories_with_skills = sum(1 for category, skills in skills_info.items() 
                                   if isinstance(skills, list) and skills and category != 'all_skills')
        
        total_categories = len([k for k in skills_info.keys() if k != 'all_skills'])
        
        if total_categories > 0:
            return (categories_with_skills / total_categories) * 100
        
        return 0
    
    def _identify_potential_indicators(self, resume_data: Dict, skill_match_result: Dict) -> List[str]:
        """Identify potential indicators in candidate profile"""
        indicators = []
        
        # High potential indicators
        if resume_data.get('years_experience', 0) >= 5:
            indicators.append("Experienced professional")
        
        if len(resume_data.get('skills', {}).get('all_skills', [])) >= 10:
            indicators.append("Diverse skill set")
        
        if resume_data.get('education', {}).get('highest_level') in ['masters', 'phd']:
            indicators.append("Advanced education")
        
        if skill_match_result.get('match_score', 0) >= 80:
            indicators.append("Strong skill alignment")
        
        if resume_data.get('projects'):
            indicators.append("Project experience")
        
        if resume_data.get('certifications'):
            indicators.append("Professional certifications")
        
        return indicators
    
    def _generate_recommendation_reasoning(self, scores: Dict, quality_metrics: Dict, job_level: str) -> List[str]:
        """Generate reasoning for recommendation"""
        reasoning = []
        
        # Skill-based reasoning
        skill_score = scores.get('skill_match', 0)
        if skill_score >= 80:
            reasoning.append("Excellent skill match with high confidence")
        elif skill_score >= 60:
            reasoning.append("Good skill alignment with some gaps")
        else:
            reasoning.append("Significant skill gaps identified")
        
        # Experience-based reasoning
        exp_score = scores.get('experience', 0)
        if exp_score >= 80:
            reasoning.append("Strong relevant experience")
        elif exp_score >= 60:
            reasoning.append("Adequate experience level")
        else:
            reasoning.append("Limited relevant experience")
        
        # Quality-based reasoning
        quality_score = quality_metrics.get('completeness_score', 0)
        if quality_score >= 80:
            reasoning.append("High-quality, complete profile")
        elif quality_score >= 60:
            reasoning.append("Good profile quality")
        else:
            reasoning.append("Incomplete or low-quality profile")
        
        return reasoning
    
    def _generate_next_steps(self, category: str, scores: Dict, quality_metrics: Dict) -> List[str]:
        """Generate next steps based on recommendation"""
        if "Strong Match" in category:
            return ["Schedule technical interview", "Prepare team introduction", "Review portfolio/projects"]
        elif "Good Match" in category:
            return ["Schedule screening call", "Verify key skills", "Check references"]
        elif "Potential Match" in category:
            return ["Initial phone screen", "Skill assessment", "Experience verification"]
        elif "Weak Match" in category:
            return ["Consider for different role", "Skill gap analysis", "Additional review"]
        else:
            return ["Do not proceed", "Consider other candidates", "Archive profile"]
    
    def _identify_key_strengths(self, scores: Dict) -> List[str]:
        """Identify key strengths from scores"""
        strengths = []
        
        for component, score in scores.items():
            if score >= 80:
                strengths.append(f"Exceptional {component.replace('_', ' ')}")
            elif score >= 70:
                strengths.append(f"Strong {component.replace('_', ' ')}")
        
        return strengths
    
    def _identify_key_concerns(self, scores: Dict, quality_metrics: Dict) -> List[str]:
        """Identify key concerns from scores and metrics"""
        concerns = []
        
        for component, score in scores.items():
            if score < 50:
                concerns.append(f"Limited {component.replace('_', ' ')}")
            elif score < 60:
                concerns.append(f"Moderate {component.replace('_', ' ')}")
        
        # Quality concerns
        if quality_metrics.get('completeness_score', 0) < 60:
            concerns.append("Incomplete profile information")
        
        if quality_metrics.get('resume_quality_score', 0) < 50:
            concerns.append("Low resume quality")
        
        return concerns
    
    def _identify_interview_focus_areas(self, quality_metrics: Dict) -> List[str]:
        """Identify areas to focus on during interview"""
        focus_areas = []
        
        if quality_metrics.get('skill_confidence', 0) < 70:
            focus_areas.append("Skill verification")
        
        if quality_metrics.get('completeness_score', 0) < 80:
            focus_areas.append("Background verification")
        
        if quality_metrics.get('data_richness', 0) < 60:
            focus_areas.append("Experience deep dive")
        
        return focus_areas
