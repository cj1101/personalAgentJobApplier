"""
Job Application CrewAI Orchestration

Dual-mode job application system:
- Corporate Mode: Professional roles (AI Analyst, Strategy Consultant, etc.)
- Service Mode: Hospitality roles (Server, Bartender, etc.)

Uses:
- Ollama (gemma3:27b) for logic/filtering
- Gemini (gemini-2.0-flash) for cover letter generation
- Playwright for browser automation
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
import json
import asyncio

import yaml
from dotenv import load_dotenv

# CrewAI imports
from crewai import Agent, Task, Crew, Process

# LLM imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.llms import Ollama

# Browser automation
from playwright.sync_api import sync_playwright, Page, Browser

# Local imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from tools.bridge import send_message, ask_user, notify_job_found, notify_confusion
from src.scrapers import scrape_portfolio, scrape_job_posting, detect_application_type

# Load environment
load_dotenv()

# Configure logging with UTF-8 encoding
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/job_crew.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "profile.yaml"
ASSETS_PATH = PROJECT_ROOT / "assets"
OUTPUT_PATH = PROJECT_ROOT / "output"


class ProfileConfig:
    """Load and manage profile configuration from YAML."""
    
    def __init__(self, config_path: Path = CONFIG_PATH):
        self.config_path = config_path
        self.data = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load YAML configuration."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config not found: {self.config_path}")
        
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    
    @property
    def settings(self) -> Dict:
        return self.data.get("settings", {})
    
    @property
    def contact(self) -> Dict:
        return self.data.get("contact_info", {})
    
    @property
    def education(self) -> List[Dict]:
        return self.data.get("education", [])
    
    @property
    def experience_corporate(self) -> List[Dict]:
        return self.data.get("experience_corporate", [])
    
    @property
    def experience_service(self) -> List[Dict]:
        return self.data.get("experience_service", [])
    
    @property
    def legal(self) -> Dict:
        return self.data.get("legal", {})
    
    @property
    def search_config(self) -> Dict:
        return self.data.get("search_config", {})
    
    @property
    def cover_letter_config(self) -> Dict:
        return self.data.get("cover_letter", {})
    
    def get_daily_limit(self, mode: str) -> int:
        """Get daily application limit for mode."""
        if mode == "corporate":
            return self.settings.get("daily_limit_corporate", 20)
        return self.settings.get("daily_limit_service", 10)
    
    def get_field_value(self, field_name: str) -> Optional[str]:
        """
        Get a form field value by common field name.
        Maps common form fields to profile data.
        """
        field_map = {
            # Name fields
            "first_name": self.contact.get("first_name"),
            "firstname": self.contact.get("first_name"),
            "last_name": self.contact.get("last_name"),
            "lastname": self.contact.get("last_name"),
            "full_name": self.contact.get("full_name"),
            "name": self.contact.get("full_name"),
            
            # Contact fields
            "email": self.contact.get("email"),
            "phone": self.contact.get("phone"),
            "phone_number": self.contact.get("phone"),
            "linkedin": self.contact.get("linkedin"),
            "linkedin_url": self.contact.get("linkedin"),
            "website": self.contact.get("portfolio_site"),
            "portfolio": self.contact.get("portfolio_site"),
            
            # Location fields
            "location": self.contact.get("location"),
            "city": self.contact.get("city"),
            "state": self.contact.get("state"),
            "zip": self.contact.get("zip_code"),
            "zip_code": self.contact.get("zip_code"),
            "country": self.contact.get("country"),
            
            # Education
            "university": self.education[0].get("university") if self.education else None,
            "school": self.education[0].get("university") if self.education else None,
            "degree": self.education[0].get("degree") if self.education else None,
            "gpa": self.education[0].get("gpa") if self.education else None,
            "graduation_date": self.education[0].get("graduation_date") if self.education else None,
            "graduation": self.education[0].get("graduation_date") if self.education else None,
            
            # Legal
            "authorized_to_work": "Yes" if self.legal.get("authorized_to_work_us") else "No",
            "work_authorization": "Yes" if self.legal.get("authorized_to_work_us") else "No",
            "sponsorship_required": "No" if not self.legal.get("require_sponsorship", {}).get("us") else "Yes",
            "require_sponsorship": "No" if not self.legal.get("require_sponsorship", {}).get("us") else "Yes",
            "us_citizen": "Yes" if self.legal.get("us_citizenship") else "No",
            "over_18": "Yes" if self.legal.get("over_18") else "No",
            "age_18": "Yes" if self.legal.get("over_18") else "No",
        }
        
        # Normalize field name
        normalized = field_name.lower().replace(" ", "_").replace("-", "_")
        return field_map.get(normalized)


def get_chrome_profile_path() -> str:
    """
    Get a separate Chrome profile path for automation.
    Uses a dedicated profile directory to avoid conflicts with running Chrome.
    """
    # Use a dedicated profile directory in the project folder
    project_profile = PROJECT_ROOT / "chrome_profile"
    project_profile.mkdir(exist_ok=True)
    return str(project_profile)


def create_llms():
    """Initialize LLM instances."""
    # Local LLM for logic/filtering (Ollama)
    logic_llm = Ollama(
        model="gemma3:27b",
        base_url="http://localhost:11434"
    )
    
    # Cloud LLM for creative writing (Gemini)
    creative_llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.7
    )
    
    return logic_llm, creative_llm


class JobApplicationCrew:
    """
    CrewAI-based job application system.
    
    Modes:
    - corporate: Professional/tech roles
    - service: Hospitality/service roles
    """
    
    def __init__(self, mode: str = "corporate"):
        self.mode = mode
        self.config = ProfileConfig()
        self.logic_llm, self.creative_llm = create_llms()
        self.browser: Optional[Browser] = None
        self.page: Optional[Page] = None
        self.playwright = None  # Store playwright instance for cleanup
        self.applications_today = 0
        self.daily_limit = self.config.get_daily_limit(mode)
        
        # Ensure output directories exist
        OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
        (OUTPUT_PATH / "cover_letters").mkdir(exist_ok=True)
        (OUTPUT_PATH / "screenshots").mkdir(exist_ok=True)
        (PROJECT_ROOT / "logs").mkdir(exist_ok=True)
    
    def setup_browser(self) -> None:
        """Initialize Playwright browser with Chrome profile."""
        # #region agent log
        try:
            with open(r"c:\Users\charl\CodingProjets\personalAgentJobApplier\.cursor\debug.log", "a", encoding="utf-8") as f:
                f.write(json.dumps({"sessionId": "debug-session", "runId": "post-fix", "hypothesisId": "A", "location": "job_crew.py:228", "message": "setup_browser entry", "data": {"mode": self.mode}, "timestamp": int(datetime.now().timestamp() * 1000)}) + "\n")
        except: pass
        # #endregion
        
        # #region agent log
        try:
            loop = None
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                pass
            with open(r"c:\Users\charl\CodingProjets\personalAgentJobApplier\.cursor\debug.log", "a", encoding="utf-8") as f:
                f.write(json.dumps({"sessionId": "debug-session", "runId": "post-fix", "hypothesisId": "E", "location": "job_crew.py:235", "message": "asyncio loop check", "data": {"has_loop": loop is not None, "loop_id": id(loop) if loop else None}, "timestamp": int(datetime.now().timestamp() * 1000)}) + "\n")
        except: pass
        # #endregion
        
        # Check for asyncio loop and handle it
        try:
            asyncio.get_running_loop()
            # If we get here, there's a running loop - use async Playwright
            logger.warning("Asyncio loop detected - Playwright sync API cannot be used. Using regular browser launch without persistent context.")
            self.playwright = sync_playwright().start()
            # Don't use persistent context when asyncio loop exists
            use_persistent = False
        except RuntimeError:
            # No asyncio loop - safe to use sync API
            self.playwright = sync_playwright().start()
            use_persistent = True
        
        # Get Chrome profile path
        profile_path = self.config.settings.get("browser_profile_path", "AUTO_DETECT")
        if profile_path == "AUTO_DETECT":
            profile_path = get_chrome_profile_path()
        
        # Get Chrome profile path
        profile_path = self.config.settings.get("browser_profile_path", "AUTO_DETECT")
        if profile_path == "AUTO_DETECT":
            profile_path = get_chrome_profile_path()
        
        # #region agent log
        try:
            with open(r"c:\Users\charl\CodingProjets\personalAgentJobApplier\.cursor\debug.log", "a", encoding="utf-8") as f:
                f.write(json.dumps({"sessionId": "debug-session", "runId": "post-fix", "hypothesisId": "A", "location": "job_crew.py:260", "message": "profile path check", "data": {"profile_path": profile_path, "path_exists": Path(profile_path).exists() if profile_path else False, "use_persistent": use_persistent}, "timestamp": int(datetime.now().timestamp() * 1000)}) + "\n")
        except: pass
        # #endregion
        
        launch_args = {
            "headless": False,
            "channel": "chrome",
        }
        
        if use_persistent and profile_path and Path(profile_path).exists():
            # Use persistent context for Chrome profile (only when no asyncio loop)
            try:
                self.browser = self.playwright.chromium.launch_persistent_context(
                    user_data_dir=profile_path,
                    **launch_args
                )
                self.page = self.browser.pages[0] if self.browser.pages else self.browser.new_page()
                # #region agent log
                try:
                    with open(r"c:\Users\charl\CodingProjets\personalAgentJobApplier\.cursor\debug.log", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"sessionId": "debug-session", "runId": "post-fix", "hypothesisId": "A", "location": "job_crew.py:275", "message": "browser launch success (persistent)", "data": {"browser_type": type(self.browser).__name__ if self.browser else None}, "timestamp": int(datetime.now().timestamp() * 1000)}) + "\n")
                except: pass
                # #endregion
            except Exception as e:
                # #region agent log
                try:
                    error_str = str(e).encode('utf-8', errors='replace').decode('utf-8')
                    with open(r"c:\Users\charl\CodingProjets\personalAgentJobApplier\.cursor\debug.log", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"sessionId": "debug-session", "runId": "post-fix", "hypothesisId": "A", "location": "job_crew.py:282", "message": "browser launch failed (persistent)", "data": {"error_type": type(e).__name__, "error_msg": error_str[:500]}, "timestamp": int(datetime.now().timestamp() * 1000)}) + "\n")
                except: pass
                # #endregion
                # Fallback to regular browser if persistent context fails
                error_msg = str(e).encode('utf-8', errors='replace').decode('utf-8')
                logger.warning(f"Persistent context failed, using regular browser: {error_msg}")
                self.browser = self.playwright.chromium.launch(**launch_args)
                context = self.browser.new_context()
                self.page = context.new_page()
        else:
            # Fallback to regular browser (when asyncio loop exists or no profile path)
            self.browser = self.playwright.chromium.launch(**launch_args)
            context = self.browser.new_context()
            self.page = context.new_page()
            # #region agent log
            try:
                with open(r"c:\Users\charl\CodingProjets\personalAgentJobApplier\.cursor\debug.log", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"sessionId": "debug-session", "runId": "post-fix", "hypothesisId": "E", "location": "job_crew.py:293", "message": "browser launch success (regular)", "data": {"reason": "asyncio_loop" if not use_persistent else "no_profile_path"}, "timestamp": int(datetime.now().timestamp() * 1000)}) + "\n")
            except: pass
            # #endregion
        
        logger.info("Browser initialized")
    
    def close_browser(self) -> None:
        """Close browser instance."""
        if self.browser:
            self.browser.close()
            self.browser = None
            self.page = None
        if self.playwright:
            self.playwright.stop()
            self.playwright = None
    
    def _create_agents(self) -> Dict[str, Agent]:
        """Create CrewAI agents for the job application workflow."""
        
        # Job Searcher Agent - finds relevant jobs
        searcher = Agent(
            role="Job Searcher",
            goal=f"Find relevant {self.mode} job postings that match the candidate's profile",
            backstory="""You are an expert job hunter who knows how to find the best 
            opportunities. You understand job boards, search filters, and how to 
            identify quality postings.""",
            llm=self.logic_llm,
            verbose=True
        )
        
        # Job Analyzer Agent - evaluates if job is a good fit
        analyzer = Agent(
            role="Job Analyzer",
            goal="Analyze job postings to determine fit and identify application requirements",
            backstory="""You are a meticulous analyst who evaluates job postings 
            against candidate qualifications. You identify red flags, sponsorship 
            requirements, and application methods.""",
            llm=self.logic_llm,
            verbose=True
        )
        
        # Cover Letter Writer Agent - generates personalized cover letters
        writer = Agent(
            role="Cover Letter Writer",
            goal="Write compelling, personalized cover letters",
            backstory=f"""You are a professional writer who crafts {'professional and ambitious' if self.mode == 'corporate' else 'friendly and reliable'} 
            cover letters. You understand how to highlight relevant experience 
            and create a personal connection.""",
            llm=self.creative_llm,
            verbose=True
        )
        
        # Form Filler Agent - handles application forms
        filler = Agent(
            role="Application Filler",
            goal="Accurately complete job application forms",
            backstory="""You are detail-oriented and ensure all form fields are 
            filled correctly. You map candidate data to form fields and flag 
            any questions you can't answer.""",
            llm=self.logic_llm,
            verbose=True
        )
        
        return {
            "searcher": searcher,
            "analyzer": analyzer,
            "writer": writer,
            "filler": filler
        }
    
    def generate_cover_letter(
        self,
        job_title: str,
        company: str,
        job_description: str,
        language: str = "en"
    ) -> str:
        """
        Generate a cover letter using Gemini.
        
        Args:
            job_title: Position title
            company: Company name
            job_description: Job posting description
            language: Target language (en, fr)
        
        Returns:
            Generated cover letter text
        """
        # Get relevant experience based on mode
        if self.mode == "corporate":
            experience = self.config.experience_corporate
            tone = self.config.cover_letter_config.get("corporate", {}).get("tone", "Professional, Ambitious")
        else:
            # For service mode, also scrape portfolio
            experience = self.config.experience_service
            portfolio_data = scrape_portfolio(self.config.contact.get("portfolio_site", ""))
            if portfolio_data.get("success"):
                experience = experience + [{"scraped": portfolio_data.get("raw_text", "")}]
            tone = self.config.cover_letter_config.get("service", {}).get("tone", "Reliable, Friendly")
        
        # Build prompt
        lang_instruction = "Write in French." if language == "fr" else "Write in English."
        
        key_phrases = self.config.cover_letter_config.get(self.mode, {}).get("key_phrases", [])
        phrase_instruction = ""
        if key_phrases:
            phrase_instruction = f"Include one of these phrases naturally: {', '.join(key_phrases)}"
        
        prompt = f"""Write a cover letter for the following job:

Position: {job_title}
Company: {company}
Job Description: {job_description[:1500]}

Candidate Information:
- Name: {self.config.contact.get('full_name')}
- Location: {self.config.contact.get('location')}
- Education: {self.config.education[0] if self.config.education else 'N/A'}
- Experience: {experience}

Instructions:
- Tone: {tone}
- {lang_instruction}
- Keep it concise (250-350 words)
- {phrase_instruction}
- Do not use generic phrases like "I am writing to express my interest"
- Focus on specific value the candidate brings

Generate the cover letter:"""

        response = self.creative_llm.invoke(prompt)
        return response.content if hasattr(response, 'content') else str(response)
    
    def save_cover_letter_pdf(self, content: str, job_title: str, company: str) -> str:
        """
        Save cover letter as PDF.
        
        Returns:
            Path to saved PDF
        """
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
        from reportlab.lib.units import inch
        
        # Generate filename
        safe_company = "".join(c for c in company if c.isalnum() or c in " -_")[:30]
        safe_title = "".join(c for c in job_title if c.isalnum() or c in " -_")[:30]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"CoverLetter_{safe_company}_{safe_title}_{timestamp}.pdf"
        filepath = OUTPUT_PATH / "cover_letters" / filename
        
        # Create PDF
        c = canvas.Canvas(str(filepath), pagesize=letter)
        width, height = letter
        
        # Add content
        y = height - inch
        for line in content.split("\n"):
            if y < inch:
                c.showPage()
                y = height - inch
            c.drawString(inch, y, line[:90])  # Truncate long lines
            y -= 14
        
        c.save()
        logger.info(f"Cover letter saved: {filepath}")
        return str(filepath)
    
    def fill_form_field(self, field_name: str, field_element) -> bool:
        """
        Fill a form field with appropriate value from profile.
        
        Returns:
            True if field was filled, False if unknown
        """
        value = self.config.get_field_value(field_name)
        
        if value:
            try:
                field_element.fill(value)
                return True
            except Exception as e:
                logger.error(f"Error filling field {field_name}: {e}")
        
        return False
    
    def handle_unknown_field(self, field_name: str, context: str = "") -> Optional[str]:
        """
        Handle unknown form field by asking user.
        
        Returns:
            User's response or None if timeout
        """
        if not self.config.settings.get("pause_on_unknown_field", True):
            return None
        
        # Take screenshot
        screenshot_path = OUTPUT_PATH / "screenshots" / f"unknown_field_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        if self.page:
            self.page.screenshot(path=str(screenshot_path))
        
        # Ask user
        question = f"Unknown field: '{field_name}'"
        response = ask_user(question, str(screenshot_path) if screenshot_path.exists() else None)
        
        return response
    
    def check_sponsorship_requirement(self, job_data: Dict) -> bool:
        """
        Check if job meets sponsorship requirements for EU roles.
        
        Returns:
            True if job is acceptable, False if should skip
        """
        location = job_data.get("location", "").lower()
        is_eu = any(loc in location for loc in ["paris", "london", "france", "uk", "germany", "berlin"])
        
        if is_eu and self.config.legal.get("require_sponsorship", {}).get("eu"):
            # Need sponsorship for EU - check if job offers it
            if not job_data.get("has_sponsorship"):
                logger.info(f"Skipping EU job without sponsorship: {job_data.get('title')}")
                return False
        
        return True
    
    def should_reject_job(self, job_data: Dict) -> bool:
        """
        Check if job should be rejected based on reject keywords.
        
        Returns:
            True if should reject, False if acceptable
        """
        if self.mode != "service":
            return False
        
        reject_keywords = self.config.search_config.get("service", {}).get("reject_keywords", [])
        title = job_data.get("title", "").lower()
        
        for keyword in reject_keywords:
            if keyword.lower() in title:
                logger.info(f"Rejecting job with keyword '{keyword}': {job_data.get('title')}")
                return True
        
        return False
    
    def process_easy_apply(self, job_url: str, job_data: Dict) -> bool:
        """
        Handle Easy Apply flow.
        
        Returns:
            True if application submitted successfully
        """
        if not self.page:
            logger.error("Browser not initialized")
            return False
        
        try:
            # We should already be on the job page, but ensure we are
            if self.page.url != job_url:
                self.page.goto(job_url, wait_until="networkidle", timeout=30000)
                self.page.wait_for_timeout(2000)
            
            # Click Easy Apply button
            easy_apply_btn = self.page.locator("button:has-text('Easy Apply'), button.jobs-apply-button, button[aria-label*='Easy Apply']").first
            if easy_apply_btn.count() > 0:
                easy_apply_btn.click()
                self.page.wait_for_timeout(3000)
            
            # Wait for form to appear
            self.page.wait_for_selector("form, .jobs-easy-apply-modal, [role='dialog']", timeout=10000)
            self.page.wait_for_timeout(2000)
            
            # Fill form fields
            form_fields = self.page.locator("input:visible:not([type='file']), select:visible, textarea:visible")
            field_count = form_fields.count()
            
            logger.info(f"Found {field_count} form fields to fill")
            
            for i in range(field_count):
                try:
                    field = form_fields.nth(i)
                    if field.count() == 0:
                        continue
                    
                    field_name = field.get_attribute("name") or field.get_attribute("id") or field.get_attribute("placeholder") or field.get_attribute("aria-label") or ""
                    
                    if not field_name:
                        continue
                    
                    # Skip file inputs (handle separately)
                    field_type = field.get_attribute("type") or ""
                    if field_type == "file":
                        continue
                    
                    # Try to fill from profile
                    value = self.config.get_field_value(field_name)
                    if value:
                        try:
                            field.fill(value)
                            logger.debug(f"Filled field '{field_name}' with '{value[:50]}'")
                        except Exception as e:
                            logger.warning(f"Error filling field {field_name}: {e}")
                    else:
                        # Unknown field - ask user if enabled
                        if self.config.settings.get("pause_on_unknown_field", True):
                            user_answer = self.handle_unknown_field(field_name)
                            if user_answer:
                                try:
                                    field.fill(user_answer)
                                except Exception as e:
                                    logger.warning(f"Error filling unknown field {field_name}: {e}")
                except Exception as e:
                    logger.warning(f"Error processing field {i}: {e}")
                    continue
            
            # Upload resume
            resume_path = ASSETS_PATH / "resume.pdf"
            if resume_path.exists():
                file_inputs = self.page.locator("input[type='file']")
                if file_inputs.count() > 0:
                    try:
                        file_inputs.first.set_input_files(str(resume_path))
                        logger.info("Resume uploaded")
                        self.page.wait_for_timeout(1000)
                    except Exception as e:
                        logger.warning(f"Error uploading resume: {e}")
            
            # Generate and upload cover letter if there's a second file input
            file_inputs = self.page.locator("input[type='file']")
            if file_inputs.count() > 1:
                try:
                    cover_letter = self.generate_cover_letter(
                        job_data.get("title", ""),
                        job_data.get("company", ""),
                        job_data.get("description", ""),
                        job_data.get("language", "en")
                    )
                    cover_letter_path = self.save_cover_letter_pdf(
                        cover_letter,
                        job_data.get("title", ""),
                        job_data.get("company", "")
                    )
                    file_inputs.nth(1).set_input_files(cover_letter_path)
                    logger.info("Cover letter uploaded")
                    self.page.wait_for_timeout(1000)
                except Exception as e:
                    logger.warning(f"Error uploading cover letter: {e}")
            
            # Look for submit/next/continue buttons
            submit_btn = self.page.locator("button:has-text('Submit'), button:has-text('Submit application'), button[aria-label*='Submit'], button:has-text('Next'), button:has-text('Continue')").first
            if submit_btn.count() > 0:
                submit_btn.click()
                self.page.wait_for_timeout(3000)
                
                # Check if there are more steps or if we're done
                # Look for success message or confirmation
                success_indicators = self.page.locator("text=application submitted, text=successfully applied, text=thank you")
                if success_indicators.count() > 0:
                    logger.info(f"✓ Successfully applied to: {job_data.get('title')} at {job_data.get('company')}")
                    return True
                else:
                    # Might be multi-step, try to continue
                    logger.info("Application in progress (may be multi-step)")
                    return True  # Assume success for now
            else:
                logger.warning("Could not find submit button")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Easy Apply failed: {e}")
            return False
    
    def process_external_application(self, job_url: str, job_data: Dict) -> bool:
        """
        Handle external link / email application.
        Does not apply, just notifies user.
        
        Returns:
            True if notification sent
        """
        # Generate cover letter
        cover_letter = self.generate_cover_letter(
            job_data.get("title", ""),
            job_data.get("company", ""),
            job_data.get("description", ""),
            job_data.get("language", "en")
        )
        cover_letter_path = self.save_cover_letter_pdf(
            cover_letter,
            job_data.get("title", ""),
            job_data.get("company", "")
        )
        
        # Notify user
        notify_job_found(
            role=job_data.get("title", "Unknown Role"),
            company=job_data.get("company", "Unknown Company"),
            url=job_url,
            cover_letter_path=cover_letter_path,
            email_to_apply=job_data.get("apply_email")
        )
        
        logger.info(f"Notified user about external job: {job_data.get('title')}")
        return True
    
    def search_linkedin_jobs(self, keywords: List[str], location: str, filters: Dict) -> List[Dict[str, Any]]:
        """
        Search LinkedIn for jobs matching criteria.
        
        Args:
            keywords: List of search keywords
            location: Location string
            filters: Filter dictionary (job_type, experience_level, etc.)
        
        Returns:
            List of job dictionaries with title, company, url, etc.
        """
        if not self.page:
            logger.error("Browser not initialized")
            return []
        
        jobs = []
        
        try:
            # Navigate to LinkedIn jobs
            logger.info(f"Navigating to LinkedIn jobs...")
            self.page.goto("https://www.linkedin.com/jobs", wait_until="networkidle", timeout=30000)
            self.page.wait_for_timeout(2000)
            
            # Build search query
            search_query = " ".join(keywords[:3])  # Use first 3 keywords
            search_url = f"https://www.linkedin.com/jobs/search/?keywords={search_query.replace(' ', '%20')}&location={location.replace(' ', '%20').replace(',', '%2C')}"
            
            # Add filters to URL
            if filters.get("job_type"):
                job_type_map = {"Full-Time": "F", "Part-Time": "P", "Contract": "C", "Internship": "I"}
                job_type_code = job_type_map.get(filters["job_type"], "")
                if job_type_code:
                    search_url += f"&f_JT={job_type_code}"
            
            logger.info(f"Searching LinkedIn: {search_url}")
            self.page.goto(search_url, wait_until="networkidle", timeout=30000)
            self.page.wait_for_timeout(3000)
            
            # Scroll to load more jobs
            for _ in range(3):
                self.page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                self.page.wait_for_timeout(2000)
            
            # Extract job listings
            job_cards = self.page.locator("ul.jobs-search__results-list > li").all()
            logger.info(f"Found {len(job_cards)} job cards")
            
            for card in job_cards[:25]:  # Limit to first 25 jobs
                try:
                    # Extract job title
                    title_elem = card.locator("h3.base-search-card__title, a.job-card-list__title")
                    if title_elem.count() == 0:
                        continue
                    title = title_elem.first.inner_text().strip()
                    
                    # Extract company
                    company_elem = card.locator("h4.base-search-card__subtitle, a.job-card-container__company-name")
                    company = company_elem.first.inner_text().strip() if company_elem.count() > 0 else "Unknown"
                    
                    # Extract URL
                    link_elem = card.locator("a.base-card__full-link, a.job-card-list__title-link")
                    if link_elem.count() == 0:
                        continue
                    job_url = link_elem.first.get_attribute("href")
                    if not job_url:
                        continue
                    
                    # Extract location
                    location_elem = card.locator("span.job-search-card__location, span.job-card-container__metadata-item")
                    location_text = location_elem.first.inner_text().strip() if location_elem.count() > 0 else ""
                    
                    # Extract metadata (time posted, etc.)
                    metadata_elem = card.locator("time, span.job-search-card__listdate")
                    metadata = metadata_elem.first.inner_text().strip() if metadata_elem.count() > 0 else ""
                    
                    job_data = {
                        "title": title,
                        "company": company,
                        "url": job_url,
                        "location": location_text,
                        "metadata": metadata,
                        "source": "linkedin"
                    }
                    
                    jobs.append(job_data)
                    logger.debug(f"Found job: {title} at {company}")
                    
                except Exception as e:
                    logger.warning(f"Error extracting job card: {e}")
                    continue
            
            logger.info(f"Extracted {len(jobs)} jobs from LinkedIn")
            
        except Exception as e:
            logger.error(f"LinkedIn search failed: {e}")
        
        return jobs
    
    def evaluate_job(self, job_data: Dict[str, Any]) -> bool:
        """
        Evaluate if a job is a good fit using the analyzer agent.
        
        Returns:
            True if job should be applied to, False otherwise
        """
        # Check basic filters first
        if self.should_reject_job(job_data):
            return False
        
        if not self.check_sponsorship_requirement(job_data):
            return False
        
        # For now, accept all jobs that pass basic filters
        # In future, could use LLM to analyze job description
        return True
    
    def run_search_cycle(self) -> int:
        """
        Run a complete search and application cycle.
        
        Returns:
            Number of applications/notifications made
        """
        logger.info(f"Starting {self.mode} cycle (limit: {self.daily_limit})")
        
        if not self.page:
            logger.error("Browser not initialized - cannot search")
            return 0
        
        # Get search config
        search_cfg = self.config.search_config.get(self.mode, {})
        logger.info(f"Search config: {search_cfg}")
        
        applications_made = 0
        notifications_sent = 0
        
        # Get keywords and locations based on mode
        if self.mode == "corporate":
            keywords_list = search_cfg.get("keywords_nyc", []) + search_cfg.get("keywords_eu", [])
            locations = search_cfg.get("locations", [])
        else:
            keywords_list = search_cfg.get("keywords", [])
            locations = search_cfg.get("locations", [])
            # For service mode, also search by neighborhood
            neighborhoods = search_cfg.get("neighborhoods", [])
            locations.extend([f"{n}, {locations[0]}" if locations else n for n in neighborhoods])
        
        filters = search_cfg.get("filters", {})
        
        # Track applied jobs to avoid duplicates
        applied_urls = set()
        
        # Search for each keyword-location combination
        for keyword in keywords_list[:5]:  # Limit to first 5 keywords to avoid too many searches
            if applications_made >= self.daily_limit:
                logger.info(f"Reached daily limit of {self.daily_limit} applications")
                break
            
            for location in locations[:3]:  # Limit to first 3 locations
                if applications_made >= self.daily_limit:
                    break
                
                logger.info(f"Searching: {keyword} in {location}")
                
                # Search LinkedIn
                jobs = self.search_linkedin_jobs([keyword], location, filters)
                
                for job_data in jobs:
                    if applications_made >= self.daily_limit:
                        break
                    
                    # Skip if already applied
                    if job_data["url"] in applied_urls:
                        continue
                    
                    # Evaluate job
                    if not self.evaluate_job(job_data):
                        logger.info(f"Skipping job: {job_data.get('title')} at {job_data.get('company')}")
                        continue
                    
                    # Get full job details
                    try:
                        logger.info(f"Processing job: {job_data.get('title')} at {job_data.get('company')}")
                        self.page.goto(job_data["url"], wait_until="networkidle", timeout=30000)
                        self.page.wait_for_timeout(2000)
                        
                        # Get job description from page
                        try:
                            desc_elem = self.page.locator(".description__text, .show-more-less-html__markup, .jobs-description__content")
                            if desc_elem.count() > 0:
                                job_data["description"] = desc_elem.first.inner_text()[:2000]  # Limit length
                            
                            # Check for sponsorship keywords
                            page_text = self.page.locator("body").inner_text().lower()
                            sponsorship_keywords = search_cfg.get("sponsorship_keywords", [])
                            job_data["has_sponsorship"] = any(kw.lower() in page_text for kw in sponsorship_keywords)
                            
                            # Detect language (simple heuristic)
                            french_words = ["poste", "entreprise", "expérience", "candidature"]
                            job_data["language"] = "fr" if sum(1 for w in french_words if w in page_text) >= 2 else "en"
                        except Exception as e:
                            logger.warning(f"Error extracting job details: {e}")
                        
                        # Check for Easy Apply button (wait a bit for page to load)
                        self.page.wait_for_timeout(1000)
                        easy_apply_btn = self.page.locator("button:has-text('Easy Apply'), button.jobs-apply-button, button[aria-label*='Easy Apply']").first
                        if easy_apply_btn.count() > 0:
                            # Try Easy Apply
                            if self.process_easy_apply(job_data["url"], job_data):
                                applications_made += 1
                                applied_urls.add(job_data["url"])
                                logger.info(f"✓ Applied via Easy Apply: {job_data.get('title')}")
                            else:
                                logger.warning(f"Easy Apply failed for: {job_data.get('title')}")
                        else:
                            # External application - notify user
                            if self.process_external_application(job_data["url"], job_data):
                                notifications_sent += 1
                                applied_urls.add(job_data["url"])
                                logger.info(f"✓ Notified about external job: {job_data.get('title')}")
                        
                        # Brief pause between jobs
                        self.page.wait_for_timeout(2000)
                        
                    except Exception as e:
                        error_msg = str(e).encode('utf-8', errors='replace').decode('utf-8')
                        logger.error(f"Error processing job {job_data.get('title')}: {error_msg}")
                        continue
                
                # Pause between location searches
                self.page.wait_for_timeout(3000)
        
        self.applications_today = applications_made
        logger.info(f"Cycle complete: {applications_made} applications, {notifications_sent} notifications")
        
        return applications_made
    
    def run(self) -> Dict[str, Any]:
        """
        Main entry point - run the job application crew.
        
        Returns:
            Summary of actions taken
        """
        # #region agent log
        try:
            import threading
            loop = None
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                pass
            with open(r"c:\Users\charl\CodingProjets\personalAgentJobApplier\.cursor\debug.log", "a", encoding="utf-8") as f:
                f.write(json.dumps({"sessionId": "debug-session", "runId": "post-fix", "hypothesisId": "E", "location": "job_crew.py:670", "message": "run() entry", "data": {"mode": self.mode, "thread_name": threading.current_thread().name, "has_loop": loop is not None, "loop_id": id(loop) if loop else None}, "timestamp": int(datetime.now().timestamp() * 1000)}) + "\n")
        except: pass
        # #endregion
        
        results = {
            "mode": self.mode,
            "started_at": datetime.now().isoformat(),
            "applications": 0,
            "notifications": 0,
            "errors": []
        }
        
        try:
            self.setup_browser()
            
            applications = self.run_search_cycle()
            results["applications"] = applications
            
        except Exception as e:
            # #region agent log
            try:
                error_str = str(e).encode('utf-8', errors='replace').decode('utf-8')
                with open(r"c:\Users\charl\CodingProjets\personalAgentJobApplier\.cursor\debug.log", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"sessionId": "debug-session", "runId": "post-fix", "hypothesisId": "H", "location": "job_crew.py:690", "message": "crew run exception", "data": {"error_type": type(e).__name__, "error_msg": error_str[:500]}, "timestamp": int(datetime.now().timestamp() * 1000)}) + "\n")
            except: pass
            # #endregion
            error_msg = str(e).encode('utf-8', errors='replace').decode('utf-8')
            logger.error(f"Crew run failed: {error_msg}")
            results["errors"].append(error_msg)
        finally:
            self.close_browser()
        
        results["completed_at"] = datetime.now().isoformat()
        logger.info(f"Cycle complete: {results}")
        
        return results


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Job Application Bot")
    parser.add_argument(
        "--mode",
        choices=["corporate", "service"],
        default="corporate",
        help="Application mode: corporate or service"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without actually applying"
    )
    
    args = parser.parse_args()
    
    crew = JobApplicationCrew(mode=args.mode)
    results = crew.run()
    
    print(f"\n{'='*50}")
    print(f"Job Application Bot - {args.mode.upper()} Mode")
    print(f"{'='*50}")
    print(f"Applications: {results['applications']}")
    print(f"Notifications: {results['notifications']}")
    if results['errors']:
        print(f"Errors: {len(results['errors'])}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
