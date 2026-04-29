from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import json
from datetime import datetime
from enhanced_resume_parser import EnhancedResumeParser
from enhanced_skill_matcher import EnhancedSkillMatcher
from enhanced_candidate_ranker import EnhancedCandidateRanker

app = Flask(__name__, static_folder='static')
CORS(app)

# Initialize enhanced components
resume_parser = EnhancedResumeParser()
skill_matcher = EnhancedSkillMatcher()
candidate_ranker = EnhancedCandidateRanker()

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'docx'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create upload directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_resume():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    job_description = request.form.get('job_description', '')
    required_skills = request.form.get('required_skills', '').split(',')
    job_level = request.form.get('job_level', 'mid')
    industry = request.form.get('industry', 'technology')
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filename = file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Enhanced resume parsing
            resume_data = resume_parser.parse_resume(filepath)
            
            # Enhanced skill matching
            skill_match_result = skill_matcher.match_skills_enhanced(
                resume_data['skills']['all_skills'], 
                required_skills,
                resume_data.get('experience_level', 'mid')
            )
            
            # Enhanced candidate ranking
            ranking_score = candidate_ranker.rank_candidate_enhanced(
                resume_data, 
                job_description, 
                skill_match_result,
                job_level,
                industry
            )
            
            # Clean up uploaded file
            os.remove(filepath)
            
            # Return comprehensive results
            return jsonify({
                'candidate_name': resume_data.get('name', 'Unknown'),
                'email': resume_data.get('email', ''),
                'phone': resume_data.get('phone', ''),
                'linkedin': resume_data.get('linkedin', ''),
                'github': resume_data.get('github', ''),
                'experience_info': resume_data.get('experience', {}),
                'education_info': resume_data.get('education', {}),
                'skills_info': resume_data.get('skills', {}),
                'certifications': resume_data.get('certifications', []),
                'projects': resume_data.get('projects', []),
                'languages': resume_data.get('languages', []),
                'years_experience': resume_data.get('years_experience', 0),
                'experience_level': resume_data.get('experience_level', 'unknown'),
                'education_level': resume_data.get('education_level', 'none'),
                'contact_quality': resume_data.get('contact_info_quality', {}),
                'resume_quality': resume_data.get('resume_quality_score', 0),
                'skill_match_result': skill_match_result,
                'ranking_result': ranking_score,
                'processing_timestamp': datetime.now().isoformat(),
                'analysis_version': 'enhanced_v2.0'
            })
            
        except Exception as e:
            return jsonify({'error': f'Error processing resume: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/health')
def health_check():
    return jsonify({'status': 'healthy', 'version': 'enhanced_v2.0'})

@app.route('/analyze_job', methods=['POST'])
def analyze_job():
    """Analyze job description to extract key requirements"""
    data = request.get_json()
    job_description = data.get('job_description', '')
    
    if not job_description:
        return jsonify({'error': 'No job description provided'}), 400
    
    try:
        # Extract key skills from job description
        job_skills = skill_matcher._extract_experience_keywords(job_description.lower())
        
        # Determine experience level requirements
        experience_level = 'mid'  # Default
        if any(word in job_description.lower() for word in ['senior', 'lead', 'principal']):
            experience_level = 'senior'
        elif any(word in job_description.lower() for word in ['junior', 'entry', 'intern']):
            experience_level = 'junior'
        
        # Determine industry
        industry = 'technology'  # Default
        if any(word in job_description.lower() for word in ['finance', 'banking', 'investment']):
            industry = 'finance'
        elif any(word in job_description.lower() for word in ['healthcare', 'medical', 'pharmaceutical']):
            industry = 'healthcare'
        
        return jsonify({
            'extracted_skills': job_skills,
            'recommended_level': experience_level,
            'industry': industry,
            'complexity': len(job_description.split())
        })
        
    except Exception as e:
        return jsonify({'error': f'Error analyzing job: {str(e)}'}), 500

@app.route('/compare_candidates', methods=['POST'])
def compare_candidates():
    """Compare multiple candidates"""
    data = request.get_json()
    candidates = data.get('candidates', [])
    
    if not candidates:
        return jsonify({'error': 'No candidates provided'}), 400
    
    try:
        # Sort candidates by overall score
        sorted_candidates = sorted(candidates, key=lambda x: x.get('overall_score', 0), reverse=True)
        
        # Generate comparison insights
        comparison = {
            'ranked_candidates': sorted_candidates,
            'top_candidate': sorted_candidates[0] if sorted_candidates else None,
            'average_score': sum(c.get('overall_score', 0) for c in candidates) / len(candidates) if candidates else 0,
            'skill_coverage': self._calculate_skill_coverage(candidates),
            'recommendations': self._generate_comparison_recommendations(sorted_candidates)
        }
        
        return jsonify(comparison)
        
    except Exception as e:
        return jsonify({'error': f'Error comparing candidates: {str(e)}'}), 500

def _calculate_skill_coverage(self, candidates):
    """Calculate skill coverage across all candidates"""
    all_skills = set()
    covered_skills = set()
    
    for candidate in candidates:
        skills = candidate.get('skills_info', {}).get('all_skills', [])
        all_skills.update(skills)
        if candidate.get('overall_score', 0) >= 70:  # Good candidates
            covered_skills.update(skills)
    
    return {
        'total_unique_skills': len(all_skills),
        'skills_covered_by_good_candidates': len(covered_skills),
        'coverage_percentage': (len(covered_skills) / len(all_skills) * 100) if all_skills else 0
    }

def _generate_comparison_recommendations(self, sorted_candidates):
    """Generate recommendations based on candidate comparison"""
    recommendations = []
    
    if not sorted_candidates:
        return recommendations
    
    top_candidate = sorted_candidates[0]
    second_candidate = sorted_candidates[1] if len(sorted_candidates) > 1 else None
    
    if top_candidate.get('overall_score', 0) >= 85:
        recommendations.append("Strongly recommend top candidate for immediate interview")
    
    if second_candidate and abs(top_candidate.get('overall_score', 0) - second_candidate.get('overall_score', 0)) < 5:
        recommendations.append("Top candidates are very close - consider interviewing both")
    
    if len(sorted_candidates) >= 3:
        third_candidate = sorted_candidates[2]
        if third_candidate.get('overall_score', 0) >= 70:
            recommendations.append("Third candidate also worth considering as backup")
    
    return recommendations

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
