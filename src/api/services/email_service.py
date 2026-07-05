"""
Email Service
=============
Handles sending emails for password reset, notifications, and alerts.
Uses SMTP configuration from environment variables with fallback to
console logging for development environments.
"""

import logging
import os
import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


# =============================================================================
# Email Configuration
# =============================================================================

class EmailConfig:
    """Email configuration loaded from environment variables."""

    def __init__(self):
        self.smtp_host: str = os.getenv("SMTP_HOST", "")
        self.smtp_port: int = int(os.getenv("SMTP_PORT", "587"))
        self.smtp_user: str = os.getenv("SMTP_USER", "")
        self.smtp_password: str = os.getenv("SMTP_PASSWORD", "")
        self.email_from: str = os.getenv("EMAIL_FROM", "noreply@quantbot.com")
        self.email_from_name: str = os.getenv("EMAIL_FROM_NAME", "QuantBot Pro")
        self.use_tls: bool = os.getenv("SMTP_USE_TLS", "true").lower() == "true"

    @property
    def is_configured(self) -> bool:
        """Check if SMTP is properly configured."""
        return bool(self.smtp_host and self.smtp_user and self.smtp_password)

    def to_dict(self) -> Dict[str, object]:
        """Return config dict (without password) for status checks."""
        return {
            "smtp_host": self.smtp_host,
            "smtp_port": self.smtp_port,
            "smtp_user": self.smtp_user,
            "email_from": self.email_from,
            "email_from_name": self.email_from_name,
            "is_configured": self.is_configured,
        }


# Global singleton
_email_config: Optional[EmailConfig] = None


def get_email_config() -> EmailConfig:
    """Get or create the global email config instance."""
    global _email_config
    if _email_config is None:
        _email_config = EmailConfig()
    return _email_config


# =============================================================================
# Email Sending
# =============================================================================


def _build_message(
    to_email: str,
    subject: str,
    html_body: str,
    text_body: Optional[str] = None,
) -> MIMEMultipart:
    """Build a multipart email message."""
    config = get_email_config()

    msg = MIMEMultipart("alternative")
    msg["From"] = f"{config.email_from_name} <{config.email_from}>"
    msg["To"] = to_email
    msg["Subject"] = subject

    # Plain text fallback
    if text_body:
        msg.attach(MIMEText(text_body, "plain"))

    # HTML body
    msg.attach(MIMEText(html_body, "html"))

    return msg


def send_email(
    to_email: str,
    subject: str,
    html_body: str,
    text_body: Optional[str] = None,
) -> bool:
    """
    Send an email via SMTP.

    Args:
        to_email: Recipient email address
        subject: Email subject line
        html_body: HTML content of the email
        text_body: Optional plain text fallback

    Returns:
        True if sent successfully, False otherwise
    """
    config = get_email_config()

    if not config.is_configured:
        logger.warning(
            "Email not configured. Set SMTP_HOST, SMTP_USER, SMTP_PASSWORD "
            "environment variables. Falling back to console log."
        )
        logger.info(
            f"[EMAIL LOG] To: {to_email}, Subject: {subject}\n"
            f"Body: {html_body[:500]}..."
        )
        return True  # Don't fail in development

    try:
        msg = _build_message(to_email, subject, html_body, text_body)

        # Create secure SSL/TLS context
        context = ssl.create_default_context()

        with smtplib.SMTP(config.smtp_host, config.smtp_port, timeout=30) as server:
            if config.use_tls:
                server.starttls(context=context)
            server.login(config.smtp_user, config.smtp_password)
            server.sendmail(config.email_from, [to_email], msg.as_string())

        logger.info(f"Email sent successfully to {to_email}: {subject}")
        return True

    except smtplib.SMTPAuthenticationError:
        logger.error("SMTP authentication failed. Check SMTP_USER and SMTP_PASSWORD.")
        return False
    except smtplib.SMTPException as e:
        logger.error(f"SMTP error sending email to {to_email}: {e}")
        return False
    except Exception as e:
        logger.error(f"Failed to send email to {to_email}: {e}")
        return False


# =============================================================================
# Password Reset Email Templates
# =============================================================================


def send_password_reset_email(to_email: str, reset_token: str, base_url: str = "http://localhost:8000") -> bool:
    """
    Send a password reset email with a reset link.

    Args:
        to_email: Recipient email address
        reset_token: One-time password reset token
        base_url: Base URL of the application (for reset link)

    Returns:
        True if sent successfully, False otherwise
    """
    reset_link = f"{base_url}/reset-password?token={reset_token}"

    subject = "Password Reset Request - QuantBot Pro"

    html_body = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
            .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
            .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                       color: white; padding: 20px; text-align: center; border-radius: 8px 8px 0 0; }}
            .content {{ background: #f9f9f9; padding: 30px; border-radius: 0 0 8px 8px; }}
            .button {{ display: inline-block; padding: 12px 30px; background: #667eea;
                       color: white; text-decoration: none; border-radius: 5px;
                       font-weight: bold; margin: 20px 0; }}
            .footer {{ margin-top: 20px; font-size: 12px; color: #999; text-align: center; }}
            .warning {{ background: #fff3cd; border: 1px solid #ffc107; padding: 10px;
                        border-radius: 5px; margin: 15px 0; font-size: 13px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h2>Password Reset Request</h2>
            </div>
            <div class="content">
                <p>Hello,</p>
                <p>We received a request to reset your password for your <strong>QuantBot Pro</strong> account.</p>

                <div style="text-align: center;">
                    <a href="{reset_link}" class="button">Reset Password</a>
                </div>

                <p>Or copy and paste this link into your browser:</p>
                <p style="word-break: break-all; font-size: 13px; color: #667eea;">{reset_link}</p>

                <div class="warning">
                    <strong>⚠️ Security Notice:</strong> This link will expire in 1 hour.
                    If you did not request a password reset, please ignore this email.
                </div>

                <p>Best regards,<br>The QuantBot Pro Team</p>
            </div>
            <div class="footer">
                <p>© {__import__('datetime').datetime.now().year} QuantBot Pro. All rights reserved.</p>
            </div>
        </div>
    </body>
    </html>
    """

    text_body = f"""
Password Reset Request - QuantBot Pro

Hello,

We received a request to reset your password for your QuantBot Pro account.

To reset your password, visit:
{reset_link}

This link will expire in 1 hour.

If you did not request a password reset, please ignore this email.

Best regards,
The QuantBot Pro Team
    """.strip()

    return send_email(to_email, subject, html_body, text_body)


def send_welcome_email(to_email: str, full_name: str) -> bool:
    """
    Send a welcome email after successful registration.

    Args:
        to_email: Recipient email address
        full_name: User's full name

    Returns:
        True if sent successfully, False otherwise
    """
    subject = "Welcome to QuantBot Pro!"

    html_body = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
            .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
            .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                       color: white; padding: 20px; text-align: center; border-radius: 8px 8px 0 0; }}
            .content {{ background: #f9f9f9; padding: 30px; border-radius: 0 0 8px 8px; }}
            .footer {{ margin-top: 20px; font-size: 12px; color: #999; text-align: center; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h2>Welcome to QuantBot Pro!</h2>
            </div>
            <div class="content">
                <p>Hi <strong>{full_name}</strong>,</p>
                <p>Thank you for creating an account with QuantBot Pro!</p>
                <p>You now have access to:</p>
                <ul>
                    <li>Real-time cryptocurrency trading signals</li>
                    <li>AI-powered market analysis</li>
                    <li>Portfolio tracking and risk management</li>
                    <li>Automated trading strategies</li>
                </ul>
                <p>Get started by connecting your exchange API keys and configuring your first strategy.</p>
                <p>Best regards,<br>The QuantBot Pro Team</p>
            </div>
            <div class="footer">
                <p>© {__import__('datetime').datetime.now().year} QuantBot Pro. All rights reserved.</p>
            </div>
        </div>
    </body>
    </html>
    """

    return send_email(to_email, subject, html_body)
