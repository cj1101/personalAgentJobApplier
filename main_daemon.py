"""
Job Bot Daemon - System Tray Application

Runs as a background daemon with:
- System tray icon (Green=Running, Red=Idle/Error)
- Scheduled daily runs at configured time
- Manual trigger option
- Status notifications
"""

import sys
import threading
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

import schedule
import time
from PIL import Image, ImageDraw
import pystray
from pystray import MenuItem as item

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.job_crew import JobApplicationCrew, ProfileConfig

# Configure logging
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "daemon.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class JobBotDaemon:
    """
    System tray daemon for job application bot.
    
    Features:
    - System tray icon with status indicator
    - Scheduled daily runs
    - Manual trigger via menu
    - Pause/Resume functionality
    """
    
    def __init__(self, run_immediately: bool = False):
        self.config = ProfileConfig()
        self.icon: Optional[pystray.Icon] = None
        self.is_running = False
        self.is_paused = False
        self.last_run: Optional[datetime] = None
        self.scheduler_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.run_immediately = run_immediately
        
        # Status
        self.status = "idle"  # idle, running, error, paused
        self.last_error: Optional[str] = None
        
        # Load schedule time from config
        self.schedule_time = self.config.settings.get("scheduler_time", "12:00")
    
    def create_icon_image(self, color: str = "green") -> Image.Image:
        """
        Create a simple colored circle icon.
        
        Args:
            color: "green" (running), "red" (error), "yellow" (paused), "gray" (idle)
        """
        size = 64
        image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        
        color_map = {
            "green": (76, 175, 80, 255),    # Running
            "red": (244, 67, 54, 255),      # Error
            "yellow": (255, 193, 7, 255),   # Paused
            "gray": (158, 158, 158, 255),   # Idle
        }
        
        fill_color = color_map.get(color, color_map["gray"])
        
        # Draw filled circle
        margin = 4
        draw.ellipse(
            [margin, margin, size - margin, size - margin],
            fill=fill_color,
            outline=(255, 255, 255, 255),
            width=2
        )
        
        return image
    
    def update_icon(self) -> None:
        """Update icon based on current status."""
        if not self.icon:
            return
        
        color_map = {
            "idle": "gray",
            "running": "green",
            "error": "red",
            "paused": "yellow"
        }
        
        color = color_map.get(self.status, "gray")
        self.icon.icon = self.create_icon_image(color)
    
    def get_status_text(self) -> str:
        """Get human-readable status."""
        status_text = f"Status: {self.status.upper()}"
        if self.last_run:
            status_text += f"\nLast run: {self.last_run.strftime('%Y-%m-%d %H:%M')}"
        if self.last_error:
            status_text += f"\nError: {self.last_error[:50]}"
        return status_text
    
    def run_corporate_cycle(self) -> None:
        """Run corporate job application cycle."""
        logger.info("Starting corporate cycle")
        self.status = "running"
        self.update_icon()
        
        try:
            crew = JobApplicationCrew(mode="corporate")
            results = crew.run()
            logger.info(f"Corporate cycle complete: {results}")
            self.last_error = None
        except Exception as e:
            logger.error(f"Corporate cycle failed: {e}")
            self.status = "error"
            self.last_error = str(e)
        finally:
            if self.status != "error":
                self.status = "idle"
            self.last_run = datetime.now()
            self.update_icon()
    
    def run_service_cycle(self) -> None:
        """Run service job application cycle."""
        logger.info("Starting service cycle")
        self.status = "running"
        self.update_icon()
        
        try:
            crew = JobApplicationCrew(mode="service")
            results = crew.run()
            logger.info(f"Service cycle complete: {results}")
            self.last_error = None
        except Exception as e:
            logger.error(f"Service cycle failed: {e}")
            self.status = "error"
            self.last_error = str(e)
        finally:
            if self.status != "error":
                self.status = "idle"
            self.last_run = datetime.now()
            self.update_icon()
    
    def run_daily_cycles(self) -> None:
        """Run both cycles in sequence (scheduled job)."""
        if self.is_paused:
            logger.info("Skipping scheduled run - daemon is paused")
            return
        
        logger.info("Starting daily job cycles")
        
        # Run corporate first
        self.run_corporate_cycle()
        
        # Brief pause between cycles
        time.sleep(30)
        
        # Run service
        self.run_service_cycle()
        
        logger.info("Daily cycles complete")
    
    def on_run_now(self, icon, item) -> None:
        """Menu action: Run both cycles now."""
        thread = threading.Thread(target=self.run_daily_cycles, daemon=True)
        thread.start()
    
    def on_run_corporate(self, icon, item) -> None:
        """Menu action: Run corporate cycle only."""
        thread = threading.Thread(target=self.run_corporate_cycle, daemon=True)
        thread.start()
    
    def on_run_service(self, icon, item) -> None:
        """Menu action: Run service cycle only."""
        thread = threading.Thread(target=self.run_service_cycle, daemon=True)
        thread.start()
    
    def on_pause_resume(self, icon, item) -> None:
        """Menu action: Toggle pause state."""
        self.is_paused = not self.is_paused
        self.status = "paused" if self.is_paused else "idle"
        self.update_icon()
        logger.info(f"Daemon {'paused' if self.is_paused else 'resumed'}")
    
    def on_quit(self, icon, item) -> None:
        """Menu action: Quit the daemon."""
        logger.info("Daemon shutting down")
        self.stop_event.set()
        icon.stop()
    
    def get_pause_text(self) -> str:
        """Get pause/resume menu text."""
        return "Resume" if self.is_paused else "Pause"
    
    def has_run_today(self) -> bool:
        """Check if we've already run today."""
        if not self.last_run:
            return False
        return self.last_run.date() == datetime.now().date()
    
    def should_run_immediately(self) -> bool:
        """Check if we should run immediately (started after scheduled time and haven't run today)."""
        if self.run_immediately:
            return True
        
        if self.has_run_today():
            return False
        
        # Check if current time is after scheduled time
        now = datetime.now()
        try:
            scheduled_hour, scheduled_minute = map(int, self.schedule_time.split(":"))
            scheduled_time_today = now.replace(hour=scheduled_hour, minute=scheduled_minute, second=0, microsecond=0)
            
            # If we're past the scheduled time today and haven't run, run now
            if now >= scheduled_time_today:
                return True
        except (ValueError, AttributeError):
            logger.warning(f"Invalid schedule time format: {self.schedule_time}")
        
        return False
    
    def scheduler_loop(self) -> None:
        """Background thread for running scheduler."""
        # Schedule daily run
        schedule.every().day.at(self.schedule_time).do(self.run_daily_cycles)
        logger.info(f"Scheduled daily run at {self.schedule_time}")
        
        # Check if we should run immediately
        if self.should_run_immediately():
            logger.info("Starting after scheduled time and haven't run today - running cycles immediately")
            thread = threading.Thread(target=self.run_daily_cycles, daemon=True)
            thread.start()
        else:
            if self.has_run_today():
                logger.info(f"Already ran today at {self.last_run.strftime('%H:%M')}. Next run: tomorrow at {self.schedule_time}")
            else:
                now = datetime.now()
                try:
                    scheduled_hour, scheduled_minute = map(int, self.schedule_time.split(":"))
                    scheduled_time_today = now.replace(hour=scheduled_hour, minute=scheduled_minute, second=0, microsecond=0)
                    if scheduled_time_today > now:
                        logger.info(f"Next run today at {self.schedule_time}")
                    else:
                        logger.info(f"Next run tomorrow at {self.schedule_time}")
                except (ValueError, AttributeError):
                    logger.info(f"Next scheduled run at {self.schedule_time}")
        
        while not self.stop_event.is_set():
            schedule.run_pending()
            time.sleep(60)  # Check every minute
    
    def create_menu(self) -> pystray.Menu:
        """Create system tray menu."""
        return pystray.Menu(
            item("Job Bot", lambda: None, enabled=False),
            item("─────────", lambda: None, enabled=False),
            item(lambda text: self.get_status_text(), lambda: None, enabled=False),
            item("─────────", lambda: None, enabled=False),
            item("Run Both Now", self.on_run_now),
            item("Run Corporate Only", self.on_run_corporate),
            item("Run Service Only", self.on_run_service),
            item("─────────", lambda: None, enabled=False),
            item(lambda text: self.get_pause_text(), self.on_pause_resume),
            item("Quit", self.on_quit)
        )
    
    def run(self) -> None:
        """Start the daemon."""
        logger.info("Job Bot Daemon starting")
        
        # Create icon
        self.icon = pystray.Icon(
            "JobBot",
            self.create_icon_image("gray"),
            "Job Bot - Idle",
            menu=self.create_menu()
        )
        
        # Start scheduler in background thread
        self.scheduler_thread = threading.Thread(target=self.scheduler_loop, daemon=True)
        self.scheduler_thread.start()
        
        # Run icon (blocking)
        logger.info("Daemon ready - system tray icon active")
        self.icon.run()


def main():
    """Entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Job Bot Daemon - System Tray Application")
    parser.add_argument(
        "--run-now",
        action="store_true",
        help="Run job cycles immediately on startup (overrides scheduled time check)"
    )
    args = parser.parse_args()
    
    print("=" * 50)
    print("Job Bot Daemon")
    print("=" * 50)
    print("Starting system tray application...")
    print("Look for the icon in your system tray (click ^ to show hidden icons).")
    print("Right-click the icon for options.")
    if args.run_now:
        print("Will run job cycles immediately on startup.")
    print("=" * 50)
    
    daemon = JobBotDaemon(run_immediately=args.run_now)
    daemon.run()


if __name__ == "__main__":
    main()
