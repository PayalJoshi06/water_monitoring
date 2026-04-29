"""
============================================================
alerts/alert_system.py
Multi-Channel Alert System for Water Anomaly Events
Channels: Email + SMS (Twilio) + Console
============================================================
"""

import os
import smtplib
import json
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from loguru import logger
from typing import Dict, List, Optional
import pandas as pd

try:
    from twilio.rest import Client as TwilioClient
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False


class AlertSystem:
    """
    Sends alerts through multiple channels when water anomalies are detected.
    
    Alert levels:
    - NORMAL: No action
    - WARNING: Email notification
    - CRITICAL: Email + SMS immediately
    """

    ALERT_MESSAGES = {
        "CRITICAL": {
            "subject": "🚨 CRITICAL: Water Leak Detected - Immediate Action Required",
            "body_template": """
CRITICAL WATER ANOMALY ALERT
============================
Time: {timestamp}
Location: {site_name} (Site: {site_code})
Alert Level: CRITICAL
Anomaly Score: {anomaly_score:.2f} / 1.00
Leak Probability: {leak_probability:.1%}
Detection Method: {detection_method}

CURRENT READINGS:
- Flow Rate: {flow_value:.2f} ft³/s (Normal: {normal_flow:.2f} ft³/s)
- Deviation: {deviation_pct:.1f}% from expected
- Z-Score: {z_score:.2f}

RECOMMENDED ACTIONS:
1. Dispatch field team to {site_name} immediately
2. Check pipe pressure at junction points
3. Review CCTV/acoustic sensors in area
4. Prepare for potential service interruption

This is an automated alert from the AI Water Monitoring System.
Dashboard: http://localhost:8501
            """
        },
        "WARNING": {
            "subject": "⚠️ WARNING: Unusual Water Pattern Detected",
            "body_template": """
WATER MONITORING WARNING
========================
Time: {timestamp}
Location: {site_name}
Alert Level: WARNING
Anomaly Score: {anomaly_score:.2f}

Monitor situation and investigate if pattern continues.
            """
        }
    }

    def __init__(self):
        self.email_config = {
            "host": os.getenv("EMAIL_HOST", "smtp.gmail.com"),
            "port": int(os.getenv("EMAIL_PORT", 587)),
            "user": os.getenv("EMAIL_USER", ""),
            "password": os.getenv("EMAIL_PASSWORD", ""),
            "to": os.getenv("ALERT_EMAIL_TO", ""),
        }

        self.twilio_config = {
            "account_sid": os.getenv("TWILIO_ACCOUNT_SID", ""),
            "auth_token": os.getenv("TWILIO_AUTH_TOKEN", ""),
            "from_number": os.getenv("TWILIO_PHONE_FROM", ""),
            "to_number": os.getenv("TWILIO_PHONE_TO", ""),
        }

        self.alert_history = []
        self.alert_log_path = "./data/alert_history.json"
        self._load_alert_history()

    def process_alerts(self, detection_results: pd.DataFrame) -> List[Dict]:
        """
        Process detection results and send alerts for anomalies.
        Returns list of alerts sent.
        """
        if detection_results.empty:
            return []

        alerts_sent = []
        critical_rows = detection_results[detection_results["alert_level"] == "CRITICAL"]
        warning_rows = detection_results[detection_results["alert_level"] == "WARNING"]

        # Process CRITICAL alerts
        for _, row in critical_rows.iterrows():
            alert = self._create_alert(row, "CRITICAL")
            if self._is_new_alert(alert):
                self._send_alert(alert)
                alerts_sent.append(alert)

        # Process WARNING alerts
        for _, row in warning_rows.iterrows():
            alert = self._create_alert(row, "WARNING")
            if self._is_new_alert(alert):
                self._send_alert(alert, sms=False)  # Only email for warnings
                alerts_sent.append(alert)

        if alerts_sent:
            self._save_alert_history()
            logger.info(f"Sent {len(alerts_sent)} alerts")

        return alerts_sent

    def _create_alert(self, row: pd.Series, level: str) -> Dict:
        """Create alert dict from detection result row."""
        return {
            "alert_id": f"ALERT_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{row.get('site_code', 'UNK')}",
            "timestamp": str(row.get("timestamp", datetime.now())),
            "site_code": str(row.get("site_code", "N/A")),
            "site_name": str(row.get("site_name", "Unknown Site")),
            "alert_level": level,
            "anomaly_score": float(row.get("anomaly_score", 0)),
            "leak_probability": float(row.get("leak_probability", 0)),
            "detection_method": str(row.get("detection_method", "Ensemble")),
            "flow_value": float(row.get("discharge_cfs", 0) or 0),
            "normal_flow": float(row.get("rolling_mean_6h", 0) or 0),
            "z_score": float(row.get("z_score", 0) or 0),
            "deviation_pct": float(row.get("pct_change", 0) or 0),
            "sent_at": datetime.now().isoformat(),
            "channels_sent": []
        }

    def _send_alert(self, alert: Dict, sms: bool = True):
        """Send alert through all configured channels."""
        level = alert["alert_level"]
        template = self.ALERT_MESSAGES.get(level, self.ALERT_MESSAGES["WARNING"])

        # Format message
        try:
            body = template["body_template"].format(**alert)
        except KeyError:
            body = f"Water anomaly detected at {alert['site_name']} - Level: {level}"

        # Console alert (always)
        logger.warning(f"\n{'='*50}\n{level} ALERT: {alert['site_name']}\nScore: {alert['anomaly_score']:.2f}\n{'='*50}")
        alert["channels_sent"].append("console")

        # Email alert
        if self._send_email(template["subject"], body):
            alert["channels_sent"].append("email")

        # SMS alert (CRITICAL only)
        if sms and level == "CRITICAL":
            sms_msg = (
                f"🚨 WATER LEAK ALERT\n"
                f"Site: {alert['site_name']}\n"
                f"Score: {alert['anomaly_score']:.2f}\n"
                f"Prob: {alert['leak_probability']:.1%}\n"
                f"Check dashboard immediately!"
            )
            if self._send_sms(sms_msg):
                alert["channels_sent"].append("sms")

        self.alert_history.append(alert)

    def _send_email(self, subject: str, body: str) -> bool:
        """Send email alert via SMTP."""
        if not self.email_config["user"] or not self.email_config["password"]:
            logger.info("Email not configured - skipping email alert")
            return False

        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = self.email_config["user"]
            msg["To"] = self.email_config["to"]

            # Plain text
            msg.attach(MIMEText(body, "plain"))

            # HTML version
            html_body = f"""
            <html><body>
            <div style="font-family: Arial; max-width: 600px; border: 2px solid #ff4444; padding: 20px; border-radius: 8px;">
            <h2 style="color: #ff4444;">{subject}</h2>
            <pre style="background: #f5f5f5; padding: 15px; border-radius: 5px;">{body}</pre>
            </div>
            </body></html>
            """
            msg.attach(MIMEText(html_body, "html"))

            with smtplib.SMTP(self.email_config["host"], self.email_config["port"]) as server:
                server.starttls()
                server.login(self.email_config["user"], self.email_config["password"])
                server.sendmail(
                    self.email_config["user"],
                    self.email_config["to"],
                    msg.as_string()
                )

            logger.success(f"Email alert sent to {self.email_config['to']}")
            return True

        except Exception as e:
            logger.error(f"Email send failed: {e}")
            return False

    def _send_sms(self, message: str) -> bool:
        """Send SMS alert via Twilio."""
        if not TWILIO_AVAILABLE:
            logger.info("Twilio not installed - skipping SMS")
            return False

        if not self.twilio_config["account_sid"] or "your_twilio" in self.twilio_config["account_sid"]:
            logger.info("Twilio not configured - skipping SMS")
            return False

        try:
            client = TwilioClient(
                self.twilio_config["account_sid"],
                self.twilio_config["auth_token"]
            )
            msg = client.messages.create(
                body=message,
                from_=self.twilio_config["from_number"],
                to=self.twilio_config["to_number"]
            )
            logger.success(f"SMS sent: {msg.sid}")
            return True

        except Exception as e:
            logger.error(f"SMS failed: {e}")
            return False

    def _is_new_alert(self, alert: Dict) -> bool:
        """Check if this is a new alert (avoid duplicate spam)."""
        # Check if same site had alert in last 30 minutes
        recent_threshold = pd.Timestamp.now() - pd.Timedelta(minutes=30)

        for hist in self.alert_history[-50:]:  # Check last 50 alerts
            if (hist["site_code"] == alert["site_code"] and
                    hist["alert_level"] == alert["alert_level"]):
                try:
                    hist_time = pd.Timestamp(hist["sent_at"])
                    if hist_time > recent_threshold:
                        return False
                except Exception:
                    pass
        return True

    def get_alert_summary(self) -> Dict:
        """Get summary statistics of all alerts."""
        if not self.alert_history:
            return {"total": 0, "critical": 0, "warning": 0}

        df = pd.DataFrame(self.alert_history)
        return {
            "total": len(df),
            "critical": len(df[df["alert_level"] == "CRITICAL"]),
            "warning": len(df[df["alert_level"] == "WARNING"]),
            "sites_affected": df["site_name"].nunique(),
            "last_alert": df["sent_at"].max() if not df.empty else None,
            "avg_anomaly_score": df["anomaly_score"].mean() if not df.empty else 0
        }

    def _load_alert_history(self):
        """Load alert history from disk."""
        if os.path.exists(self.alert_log_path):
            try:
                with open(self.alert_log_path) as f:
                    self.alert_history = json.load(f)
                logger.info(f"Loaded {len(self.alert_history)} historical alerts")
            except Exception:
                self.alert_history = []

    def _save_alert_history(self):
        """Save alert history to disk."""
        os.makedirs(os.path.dirname(self.alert_log_path), exist_ok=True)
        with open(self.alert_log_path, "w") as f:
            json.dump(self.alert_history[-1000:], f, indent=2, default=str)
