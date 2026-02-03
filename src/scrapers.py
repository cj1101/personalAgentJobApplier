"""
Portfolio and Job Posting Scrapers

This module provides scraping utilities for:
1. User's portfolio website (to extract service experience)
2. Job posting pages (to extract details and detect application type)
"""

import re
import logging
from typing import Optional, Dict, List, Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Request settings
DEFAULT_TIMEOUT = 15
DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


def scrape_portfolio(url: str) -> Dict[str, Any]:
    """
    Scrape service/hospitality experience from user's portfolio site.
    
    Looks for sections containing keywords like:
    - "Service Experience"
    - "Hospitality"
    - "Work Experience"
    - "Employment"
    
    Args:
        url: Portfolio website URL
    
    Returns:
        Dict containing:
        - success: bool
        - service_experience: list of experience items
        - skills: list of extracted skills
        - raw_text: raw text content from relevant sections
        - error: error message if failed
    """
    result = {
        "success": False,
        "service_experience": [],
        "skills": [],
        "raw_text": "",
        "error": None
    }
    
    try:
        response = requests.get(
            url,
            headers=DEFAULT_HEADERS,
            timeout=DEFAULT_TIMEOUT
        )
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, "lxml")
        
        # Remove script and style elements
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()
        
        # Keywords to identify service/hospitality sections
        service_keywords = [
            "service experience",
            "hospitality",
            "restaurant",
            "food service",
            "front of house",
            "server",
            "waiter",
            "bartender",
            "barista",
            "customer service",
            "work experience",
            "employment history",
            "professional experience"
        ]
        
        # Find relevant sections
        relevant_sections = []
        
        # Look for headings that match keywords
        for heading in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
            heading_text = heading.get_text().lower().strip()
            if any(kw in heading_text for kw in service_keywords):
                # Get the content following this heading
                section_content = []
                for sibling in heading.find_next_siblings():
                    if sibling.name and sibling.name.startswith("h"):
                        break  # Stop at next heading
                    section_content.append(sibling.get_text(separator=" ", strip=True))
                
                if section_content:
                    relevant_sections.append({
                        "heading": heading.get_text().strip(),
                        "content": " ".join(section_content)
                    })
        
        # Also look for elements with relevant class/id names
        for attr in ["class", "id"]:
            for element in soup.find_all(attrs={attr: True}):
                attr_value = " ".join(element.get(attr, [])) if isinstance(element.get(attr), list) else element.get(attr, "")
                if any(kw.replace(" ", "") in attr_value.lower().replace(" ", "") for kw in service_keywords):
                    content = element.get_text(separator=" ", strip=True)
                    if content and len(content) > 50:  # Minimum content length
                        relevant_sections.append({
                            "heading": f"Section ({attr}={attr_value})",
                            "content": content
                        })
        
        # Extract experience items from sections
        experiences = []
        all_text = []
        
        for section in relevant_sections:
            all_text.append(f"{section['heading']}: {section['content']}")
            
            # Try to parse structured experience (Role at Company, Duration)
            content = section["content"]
            
            # Pattern: Role at/@ Company (Date - Date) or similar
            exp_patterns = [
                r"([A-Za-z\s/]+)\s+(?:at|@)\s+([A-Za-z\s&']+)[\s,]*\(?(\d{4}|\w+\s*\d{4})?\s*[-–]\s*(\d{4}|\w+\s*\d{4}|Present|Current)?\)?",
                r"([A-Za-z\s/]+)\s*[-–]\s*([A-Za-z\s&']+)",
            ]
            
            for pattern in exp_patterns:
                matches = re.findall(pattern, content, re.IGNORECASE)
                for match in matches:
                    if len(match) >= 2:
                        exp = {
                            "role": match[0].strip(),
                            "company": match[1].strip() if len(match) > 1 else "",
                            "duration": f"{match[2]} - {match[3]}" if len(match) > 3 and match[2] else ""
                        }
                        if exp["role"] and len(exp["role"]) > 3:
                            experiences.append(exp)
        
        # Extract skills
        skill_keywords = [
            "pos", "point of sale", "customer service", "food safety",
            "servsafe", "teamwork", "communication", "multitasking",
            "cash handling", "inventory", "scheduling", "training",
            "wine knowledge", "cocktails", "mixology", "barista",
            "espresso", "coffee", "food preparation", "sanitation"
        ]
        
        full_text = " ".join(all_text).lower()
        found_skills = [skill for skill in skill_keywords if skill in full_text]
        
        result.update({
            "success": True,
            "service_experience": experiences[:10],  # Limit to 10
            "skills": list(set(found_skills)),
            "raw_text": "\n\n".join(all_text)[:5000]  # Limit text size
        })
        
    except requests.RequestException as e:
        result["error"] = f"Request failed: {str(e)}"
        logger.error(f"Portfolio scrape failed: {e}")
    except Exception as e:
        result["error"] = f"Parsing failed: {str(e)}"
        logger.error(f"Portfolio parse failed: {e}")
    
    return result


def scrape_job_posting(url: str) -> Dict[str, Any]:
    """
    Scrape job posting details from a URL.
    
    Args:
        url: Job posting URL
    
    Returns:
        Dict containing:
        - success: bool
        - title: job title
        - company: company name
        - location: job location
        - description: job description text
        - requirements: list of requirements
        - application_type: "easy_apply", "external_link", or "email"
        - apply_email: email address if apply via email
        - apply_url: external application URL if applicable
        - language: detected language (en, fr, etc.)
        - has_sponsorship: bool if sponsorship keywords found
    """
    result = {
        "success": False,
        "title": "",
        "company": "",
        "location": "",
        "description": "",
        "requirements": [],
        "application_type": "unknown",
        "apply_email": None,
        "apply_url": None,
        "language": "en",
        "has_sponsorship": False,
        "error": None
    }
    
    try:
        response = requests.get(
            url,
            headers=DEFAULT_HEADERS,
            timeout=DEFAULT_TIMEOUT
        )
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, "lxml")
        
        # Remove unwanted elements
        for element in soup(["script", "style"]):
            element.decompose()
        
        # Get page text for analysis
        page_text = soup.get_text(separator=" ", strip=True)
        
        # Detect language (simple heuristic)
        french_words = ["poste", "entreprise", "expérience", "candidature", "salaire"]
        if sum(1 for w in french_words if w in page_text.lower()) >= 2:
            result["language"] = "fr"
        
        # Check for sponsorship keywords
        sponsorship_keywords = [
            "visa sponsorship", "work permit", "sponsorship available",
            "willing to sponsor", "visa sponsor", "work authorization",
            "sponsorship provided", "visa support"
        ]
        result["has_sponsorship"] = any(kw in page_text.lower() for kw in sponsorship_keywords)
        
        # Try to find email in page
        email_pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
        emails = re.findall(email_pattern, page_text)
        
        # Filter out common non-application emails
        ignore_domains = ["example.com", "test.com", "email.com"]
        emails = [e for e in emails if not any(d in e.lower() for d in ignore_domains)]
        
        if emails:
            # Look for context suggesting this is an application email
            apply_email_context = ["send resume", "email resume", "apply", "submit", "contact"]
            for email in emails:
                # Check if email appears near apply-related text
                email_idx = page_text.lower().find(email.lower())
                if email_idx != -1:
                    context_window = page_text[max(0, email_idx-100):email_idx+100].lower()
                    if any(ctx in context_window for ctx in apply_email_context):
                        result["apply_email"] = email
                        result["application_type"] = "email"
                        break
        
        # Try to extract structured data (common patterns)
        # Title
        for selector in ["h1", ".job-title", "[data-testid='job-title']", ".posting-title"]:
            element = soup.select_one(selector)
            if element:
                result["title"] = element.get_text(strip=True)
                break
        
        # Company
        for selector in [".company-name", "[data-testid='company-name']", ".employer"]:
            element = soup.select_one(selector)
            if element:
                result["company"] = element.get_text(strip=True)
                break
        
        # Location
        for selector in [".location", "[data-testid='location']", ".job-location"]:
            element = soup.select_one(selector)
            if element:
                result["location"] = element.get_text(strip=True)
                break
        
        # Description
        for selector in [".description", ".job-description", "[data-testid='job-description']", "article"]:
            element = soup.select_one(selector)
            if element:
                result["description"] = element.get_text(separator="\n", strip=True)[:3000]
                break
        
        if not result["description"]:
            # Fallback: get main content
            main = soup.find("main") or soup.find("article") or soup.find("body")
            if main:
                result["description"] = main.get_text(separator="\n", strip=True)[:3000]
        
        result["success"] = True
        
    except requests.RequestException as e:
        result["error"] = f"Request failed: {str(e)}"
        logger.error(f"Job scrape failed: {e}")
    except Exception as e:
        result["error"] = f"Parsing failed: {str(e)}"
        logger.error(f"Job parse failed: {e}")
    
    return result


def detect_application_type(page_html: str, page_url: str) -> Dict[str, Any]:
    """
    Detect the type of application from page content.
    
    Returns:
        Dict with:
        - type: "easy_apply", "external", "email", "unknown"
        - details: relevant details (URL, email, etc.)
    """
    soup = BeautifulSoup(page_html, "lxml")
    page_text = soup.get_text().lower()
    
    result = {"type": "unknown", "details": {}}
    
    # Check for Easy Apply button
    easy_apply_patterns = [
        "easy apply",
        "quick apply",
        "apply now",
        "one-click apply",
        "instant apply"
    ]
    
    for pattern in easy_apply_patterns:
        buttons = soup.find_all(["button", "a"], string=re.compile(pattern, re.IGNORECASE))
        if buttons:
            result["type"] = "easy_apply"
            return result
    
    # Check for external link
    external_patterns = [
        "apply on company",
        "apply on employer",
        "external site",
        "company website"
    ]
    
    for pattern in external_patterns:
        if pattern in page_text:
            # Try to find the external URL
            links = soup.find_all("a", href=True)
            for link in links:
                if any(kw in link.get_text().lower() for kw in ["apply", "external", "company site"]):
                    result["type"] = "external"
                    result["details"]["url"] = link["href"]
                    return result
    
    # Check for email application
    email_pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
    emails = re.findall(email_pattern, page_text)
    
    email_context_keywords = ["send resume", "email resume", "email your", "submit to"]
    for kw in email_context_keywords:
        if kw in page_text and emails:
            result["type"] = "email"
            result["details"]["email"] = emails[0]
            return result
    
    return result


def extract_form_fields(page_html: str) -> List[Dict[str, str]]:
    """
    Extract form fields from an application page.
    
    Returns:
        List of dicts with field info (name, type, label, required)
    """
    soup = BeautifulSoup(page_html, "lxml")
    fields = []
    
    # Find all form inputs
    for form in soup.find_all("form"):
        for field in form.find_all(["input", "select", "textarea"]):
            field_info = {
                "name": field.get("name", ""),
                "id": field.get("id", ""),
                "type": field.get("type", "text"),
                "label": "",
                "required": field.has_attr("required"),
                "placeholder": field.get("placeholder", "")
            }
            
            # Try to find associated label
            field_id = field.get("id")
            if field_id:
                label = soup.find("label", {"for": field_id})
                if label:
                    field_info["label"] = label.get_text(strip=True)
            
            # Skip hidden and submit fields
            if field_info["type"] not in ["hidden", "submit", "button"]:
                fields.append(field_info)
    
    return fields
