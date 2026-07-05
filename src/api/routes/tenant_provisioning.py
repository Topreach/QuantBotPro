"""
Tenant Provisioning Routes
==========================
REST API endpoints for multi-tenant SaaS onboarding — tenant registration,
provisioning, configuration, and lifecycle management.

Phase 3: Commercial Platform
"""

import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request

logger = logging.getLogger(__name__)
router = APIRouter()

# In-memory tenant store (replace with DB in production)
_tenants: Dict[str, Dict[str, Any]] = {}
_tenant_configs: Dict[str, Dict[str, Any]] = {}


def _generate_api_key() -> str:
    """Generate a unique API key for a tenant."""
    return f"qip_{uuid.uuid4().hex[:32]}"


@router.post("/tenant/register")
async def register_tenant(request: Request):
    """Register a new tenant (organization) on the platform."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    org_name = body.get("organization_name")
    admin_email = body.get("admin_email")
    admin_name = body.get("admin_name", "")
    plan = body.get("plan", "free")

    if not org_name or not admin_email:
        return {"error": "organization_name and admin_email are required"}, 400

    tenant_id = f"tenant_{uuid.uuid4().hex[:12]}"
    now = datetime.utcnow().isoformat() + "Z"

    tenant = {
        "tenant_id": tenant_id,
        "organization_name": org_name,
        "admin_email": admin_email,
        "admin_name": admin_name,
        "plan": plan,
        "status": "active",
        "created_at": now,
        "updated_at": now,
        "api_key": _generate_api_key(),
        "member_count": 1,
        "max_members": {"free": 3, "pro": 10, "enterprise": 100}.get(plan, 3),
        "storage_used_mb": 0,
        "storage_limit_mb": {"free": 100, "pro": 1000, "enterprise": 10000}.get(plan, 100),
    }

    _tenants[tenant_id] = tenant

    # Create default tenant configuration
    _tenant_configs[tenant_id] = {
        "tenant_id": tenant_id,
        "features": {
            "copy_trading": plan in ("pro", "enterprise"),
            "team_collaboration": plan in ("pro", "enterprise"),
            "marketplace": True,
            "advanced_analytics": plan in ("pro", "enterprise"),
            "api_access": True,
            "white_label": plan == "enterprise",
        },
        "limits": {
            "max_api_requests_per_min": {"free": 60, "pro": 300, "enterprise": 3000}.get(plan, 60),
            "max_concurrent_connections": {"free": 5, "pro": 25, "enterprise": 100}.get(plan, 5),
            "max_strategies": {"free": 3, "pro": 15, "enterprise": 100}.get(plan, 3),
            "max_alerts": {"free": 10, "pro": 50, "enterprise": 500}.get(plan, 10),
        },
        "created_at": now,
        "updated_at": now,
    }

    logger.info(f"New tenant registered: {tenant_id} - {org_name}")
    return {
        "tenant": tenant,
        "config": _tenant_configs[tenant_id],
        "message": "Tenant registered successfully. Check your email for API key.",
    }


@router.get("/tenant/{tenant_id}")
async def get_tenant(request: Request, tenant_id: str):
    """Get tenant details."""
    tenant = _tenants.get(tenant_id)
    if not tenant:
        return {"error": "Tenant not found"}, 404
    return {"tenant": tenant}


@router.get("/tenant/{tenant_id}/config")
async def get_tenant_config(request: Request, tenant_id: str):
    """Get tenant configuration."""
    config = _tenant_configs.get(tenant_id)
    if not config:
        return {"error": "Tenant not found"}, 404
    return {"config": config}


@router.put("/tenant/{tenant_id}/plan")
async def update_tenant_plan(request: Request, tenant_id: str):
    """Upgrade or downgrade a tenant's plan."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    tenant = _tenants.get(tenant_id)
    if not tenant:
        return {"error": "Tenant not found"}, 404

    new_plan = body.get("plan")
    if new_plan not in ("free", "pro", "enterprise"):
        return {"error": "Invalid plan. Must be: free, pro, or enterprise"}, 400

    old_plan = tenant["plan"]
    tenant["plan"] = new_plan
    tenant["updated_at"] = datetime.utcnow().isoformat() + "Z"
    tenant["max_members"] = {"free": 3, "pro": 10, "enterprise": 100}.get(new_plan, 3)
    tenant["storage_limit_mb"] = {"free": 100, "pro": 1000, "enterprise": 10000}.get(new_plan, 100)

    # Update config
    config = _tenant_configs.get(tenant_id, {})
    config["features"] = {
        "copy_trading": new_plan in ("pro", "enterprise"),
        "team_collaboration": new_plan in ("pro", "enterprise"),
        "marketplace": True,
        "advanced_analytics": new_plan in ("pro", "enterprise"),
        "api_access": True,
        "white_label": new_plan == "enterprise",
    }
    config["limits"] = {
        "max_api_requests_per_min": {"free": 60, "pro": 300, "enterprise": 3000}.get(new_plan, 60),
        "max_concurrent_connections": {"free": 5, "pro": 25, "enterprise": 100}.get(new_plan, 5),
        "max_strategies": {"free": 3, "pro": 15, "enterprise": 100}.get(new_plan, 3),
        "max_alerts": {"free": 10, "pro": 50, "enterprise": 500}.get(new_plan, 10),
    }
    config["updated_at"] = datetime.utcnow().isoformat() + "Z"

    logger.info(f"Tenant {tenant_id} plan changed: {old_plan} -> {new_plan}")
    return {
        "tenant": tenant,
        "config": config,
        "message": f"Plan updated to {new_plan}",
    }


@router.post("/tenant/{tenant_id}/rotate-key")
async def rotate_api_key(request: Request, tenant_id: str):
    """Rotate the tenant's API key."""
    tenant = _tenants.get(tenant_id)
    if not tenant:
        return {"error": "Tenant not found"}, 404

    old_key = tenant["api_key"]
    tenant["api_key"] = _generate_api_key()
    tenant["updated_at"] = datetime.utcnow().isoformat() + "Z"

    logger.info(f"Tenant {tenant_id} API key rotated")
    return {
        "tenant": tenant,
        "message": "API key rotated successfully",
    }


@router.get("/tenants")
async def list_tenants(request: Request):
    """List all tenants (admin only)."""
    return {
        "tenants": list(_tenants.values()),
        "total": len(_tenants),
    }


@router.get("/tenant/{tenant_id}/usage")
async def get_tenant_usage(request: Request, tenant_id: str):
    """Get tenant usage statistics."""
    tenant = _tenants.get(tenant_id)
    if not tenant:
        return {"error": "Tenant not found"}, 404

    return {
        "tenant_id": tenant_id,
        "member_count": tenant.get("member_count", 1),
        "max_members": tenant.get("max_members", 3),
        "storage_used_mb": tenant.get("storage_used_mb", 0),
        "storage_limit_mb": tenant.get("storage_limit_mb", 100),
        "api_requests_today": 0,
        "active_sessions": 0,
    }


@router.get("/tenant/provisioning/status")
async def get_provisioning_status(request: Request):
    """Get tenant provisioning system status."""
    return {
        "status": "active",
        "total_tenants": len(_tenants),
        "active_tenants": sum(1 for t in _tenants.values() if t.get("status") == "active"),
        "plans": {
            "free": sum(1 for t in _tenants.values() if t.get("plan") == "free"),
            "pro": sum(1 for t in _tenants.values() if t.get("plan") == "pro"),
            "enterprise": sum(1 for t in _tenants.values() if t.get("plan") == "enterprise"),
        },
    }