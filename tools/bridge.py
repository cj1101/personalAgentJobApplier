"""
OpenClaw WhatsApp Bridge - File-Based Communication

This module provides file-based messaging between the job bot and WhatsApp
via the OpenClaw bridge protocol.

Outbox: bridge/outbox.json - Messages to send to user
Inbox:  bridge/inbox.txt   - User responses
Attachments: bridge/attachments/ - PDF files to send
"""

import json
import shutil
import time
from pathlib import Path
from datetime import datetime
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# Base paths
PROJECT_ROOT = Path(__file__).parent.parent
BRIDGE_DIR = PROJECT_ROOT / "bridge"
OUTBOX_PATH = BRIDGE_DIR / "outbox.json"
INBOX_PATH = BRIDGE_DIR / "inbox.txt"
ATTACHMENTS_DIR = BRIDGE_DIR / "attachments"


def ensure_bridge_dirs() -> None:
    """Create bridge directories if they don't exist."""
    BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)


def send_message(
    text: str,
    attachment_path: Optional[str] = None,
    priority: str = "normal"
) -> bool:
    """
    Send a message to the user via WhatsApp bridge.
    
    Args:
        text: Message text to send
        attachment_path: Optional path to file attachment (e.g., PDF cover letter)
        priority: Message priority ("normal", "high", "urgent")
    
    Returns:
        True if message was queued successfully
    """
    ensure_bridge_dirs()
    
    message = {
        "id": f"msg_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        "timestamp": datetime.now().isoformat(),
        "text": text,
        "priority": priority,
        "attachment": None,
        "status": "pending"
    }
    
    # Handle attachment
    if attachment_path:
        source_path = Path(attachment_path)
        if source_path.exists():
            # Copy to attachments directory with unique name
            dest_name = f"{message['id']}_{source_path.name}"
            dest_path = ATTACHMENTS_DIR / dest_name
            shutil.copy2(source_path, dest_path)
            message["attachment"] = str(dest_path)
            logger.info(f"Attachment copied: {dest_path}")
        else:
            logger.warning(f"Attachment not found: {attachment_path}")
    
    # Load existing outbox or create new
    outbox_data = {"messages": []}
    if OUTBOX_PATH.exists():
        try:
            with open(OUTBOX_PATH, "r", encoding="utf-8") as f:
                outbox_data = json.load(f)
        except json.JSONDecodeError:
            logger.warning("Corrupted outbox.json, creating new")
    
    # Append message
    outbox_data["messages"].append(message)
    outbox_data["last_updated"] = datetime.now().isoformat()
    
    # Write back
    with open(OUTBOX_PATH, "w", encoding="utf-8") as f:
        json.dump(outbox_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Message queued: {message['id']}")
    return True


def notify_job_found(
    role: str,
    company: str,
    url: str,
    cover_letter_path: Optional[str] = None,
    email_to_apply: Optional[str] = None
) -> bool:
    """
    Notify user about a job that requires manual action.
    
    Args:
        role: Job title
        company: Company name
        url: Job posting URL
        cover_letter_path: Path to generated cover letter PDF
        email_to_apply: Email address if application is via email
    
    Returns:
        True if notification was sent
    """
    text_parts = [
        f"Found: {role} at {company}",
        f"Link: {url}"
    ]
    
    if email_to_apply:
        text_parts.append(f"Apply via Email: {email_to_apply}")
    
    if cover_letter_path:
        text_parts.append("Cover letter attached.")
    
    return send_message(
        text="\n".join(text_parts),
        attachment_path=cover_letter_path,
        priority="high"
    )


def notify_confusion(
    question: str,
    screenshot_path: Optional[str] = None,
    context: str = ""
) -> bool:
    """
    Notify user when the bot encounters an unknown form field.
    
    Args:
        question: The confusing question/field
        screenshot_path: Path to screenshot of the form
        context: Additional context about the application
    
    Returns:
        True if notification was sent
    """
    text_parts = [
        "Need help with form field:",
        f"Question: {question}"
    ]
    
    if context:
        text_parts.append(f"Context: {context}")
    
    text_parts.append("Please reply with your answer.")
    
    return send_message(
        text="\n".join(text_parts),
        attachment_path=screenshot_path,
        priority="urgent"
    )


def ask_user(
    question: str,
    screenshot_path: Optional[str] = None,
    timeout_seconds: int = 3600,
    poll_interval: int = 10
) -> Optional[str]:
    """
    Ask user a question and wait for response via inbox.txt.
    
    This is a blocking call that polls for user response.
    
    Args:
        question: Question to ask
        screenshot_path: Optional screenshot for context
        timeout_seconds: How long to wait for response (default 1 hour)
        poll_interval: How often to check inbox (default 10 seconds)
    
    Returns:
        User's response text, or None if timeout
    """
    ensure_bridge_dirs()
    
    # Clear any existing inbox
    if INBOX_PATH.exists():
        INBOX_PATH.unlink()
    
    # Send the question
    notify_confusion(question, screenshot_path)
    
    logger.info(f"Waiting for user response (timeout: {timeout_seconds}s)")
    
    start_time = time.time()
    while time.time() - start_time < timeout_seconds:
        if INBOX_PATH.exists():
            try:
                with open(INBOX_PATH, "r", encoding="utf-8") as f:
                    response = f.read().strip()
                
                if response:
                    # Clear inbox after reading
                    INBOX_PATH.unlink()
                    logger.info(f"User response received: {response[:50]}...")
                    return response
            except Exception as e:
                logger.error(f"Error reading inbox: {e}")
        
        time.sleep(poll_interval)
    
    logger.warning("Timeout waiting for user response")
    return None


def clear_outbox() -> None:
    """Clear all pending messages from outbox."""
    if OUTBOX_PATH.exists():
        with open(OUTBOX_PATH, "w", encoding="utf-8") as f:
            json.dump({"messages": [], "last_updated": datetime.now().isoformat()}, f)
        logger.info("Outbox cleared")


def get_pending_messages() -> list:
    """Get list of pending messages in outbox."""
    if not OUTBOX_PATH.exists():
        return []
    
    try:
        with open(OUTBOX_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return [m for m in data.get("messages", []) if m.get("status") == "pending"]
    except Exception as e:
        logger.error(f"Error reading outbox: {e}")
        return []


def mark_message_sent(message_id: str) -> bool:
    """Mark a message as sent in the outbox."""
    if not OUTBOX_PATH.exists():
        return False
    
    try:
        with open(OUTBOX_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        for msg in data.get("messages", []):
            if msg.get("id") == message_id:
                msg["status"] = "sent"
                msg["sent_at"] = datetime.now().isoformat()
                break
        
        with open(OUTBOX_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        return True
    except Exception as e:
        logger.error(f"Error updating message status: {e}")
        return False


# Convenience aliases
send = send_message
ask = ask_user
