"""
Team Collaboration Routes
=========================
REST API endpoints for team management — create/manage teams, invite members,
share portfolios, and collaborate on strategies.

Phase 3: Commercial Platform
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_team_engine(request: Request) -> Any:
    """Extract TeamCollaborationEngine from app state."""
    return getattr(request.app.state, "team_collaboration_engine", None)


@router.get("/teams")
async def list_user_teams(request: Request, user_id: Optional[str] = "anonymous"):
    """Get all teams the authenticated user belongs to."""
    engine = _get_team_engine(request)
    if engine is None:
        return {"teams": [], "total": 0}

    teams = engine.get_user_teams(user_id)
    return {
        "teams": [
            {
                "id": t.id,
                "name": t.name,
                "description": t.description,
                "plan": t.plan.value,
                "owner_id": t.owner_id,
                "member_count": t.member_count,
                "total_pnl": t.total_pnl,
                "total_assets": t.total_assets,
                "is_active": t.is_active,
                "created_at": t.created_at,
                "portfolio_count": getattr(t, 'portfolio_count', 0),
                "active_sessions": getattr(t, 'active_sessions', 0),
            }
            for t in teams
        ],
        "total": len(teams),
    }


@router.post("/teams")
async def create_team(request: Request):
    """Create a new team."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    engine = _get_team_engine(request)
    if engine is None:
        return {"error": "Team collaboration engine not initialized"}, 503

    name = body.get("name")
    owner_id = body.get("owner_id", "anonymous")
    description = body.get("description", "")
    plan = body.get("plan", "free")

    if not name:
        return {"error": "Team name is required"}, 400

    team = engine.create_team(
        name=name,
        owner_id=owner_id,
        description=description,
        plan=plan,
    )

    if not team:
        return {"error": "Failed to create team"}, 500

    return {
        "team": {
            "id": team.id,
            "name": team.name,
            "description": team.description,
            "plan": team.plan.value,
            "owner_id": team.owner_id,
            "member_count": team.member_count,
            "created_at": team.created_at,
        },
        "message": "Team created successfully",
    }


@router.get("/teams/{team_id}")
async def get_team(request: Request, team_id: str):
    """Get detailed information about a specific team."""
    engine = _get_team_engine(request)
    if engine is None:
        return {"error": "Team collaboration engine not initialized"}, 503

    team = engine.get_team(team_id)
    if not team:
        return {"error": "Team not found"}, 404

    return {
        "team": {
            "id": team.id,
            "name": team.name,
            "description": team.description,
            "plan": team.plan.value,
            "owner_id": team.owner_id,
            "member_count": team.member_count,
            "total_pnl": team.total_pnl,
            "total_assets": team.total_assets,
            "is_active": team.is_active,
            "created_at": team.created_at,
            "updated_at": team.updated_at,
        }
    }


@router.get("/teams/{team_id}/members")
async def get_team_members(request: Request, team_id: str):
    """Get all members of a team."""
    engine = _get_team_engine(request)
    if engine is None:
        return {"members": [], "total": 0}

    members = engine.get_team_members(team_id)
    return {
        "members": [
            {
                "id": m.id,
                "user_id": m.user_id,
                "user_name": m.user_name,
                "user_email": m.user_email,
                "role": m.role.value,
                "joined_at": m.joined_at,
                "last_active": m.last_active,
                "contributed_pnl": m.contributed_pnl,
                "is_active": m.is_active,
            }
            for m in members
        ],
        "total": len(members),
    }


@router.post("/teams/{team_id}/members")
async def add_team_member(request: Request, team_id: str):
    """Add a member to a team."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    engine = _get_team_engine(request)
    if engine is None:
        return {"error": "Team collaboration engine not initialized"}, 503

    user_id = body.get("user_id")
    user_name = body.get("user_name", "Unknown")
    user_email = body.get("user_email", "")
    role = body.get("role", "viewer")

    if not user_id:
        return {"error": "user_id is required"}, 400

    member = engine.add_member(
        team_id=team_id,
        user_id=user_id,
        user_name=user_name,
        user_email=user_email,
        role=role,
    )

    if not member:
        return {"error": "Failed to add member. Check plan limits or team exists."}, 400

    return {
        "member": {
            "id": member.id,
            "user_id": member.user_id,
            "user_name": member.user_name,
            "role": member.role.value,
            "joined_at": member.joined_at,
        },
        "message": "Member added successfully",
    }


@router.delete("/teams/{team_id}/members/{user_id}")
async def remove_team_member(request: Request, team_id: str, user_id: str):
    """Remove a member from a team."""
    engine = _get_team_engine(request)
    if engine is None:
        return {"error": "Team collaboration engine not initialized"}, 503

    success = engine.remove_member(team_id, user_id)
    if not success:
        return {"error": "Member not found"}, 404

    return {"message": "Member removed successfully"}


@router.put("/teams/{team_id}/members/{user_id}/role")
async def update_member_role(request: Request, team_id: str, user_id: str):
    """Update a member's role within a team."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    engine = _get_team_engine(request)
    if engine is None:
        return {"error": "Team collaboration engine not initialized"}, 503

    new_role = body.get("role")
    if not new_role:
        return {"error": "role is required"}, 400

    success = engine.update_member_role(team_id, user_id, new_role)
    if not success:
        return {"error": "Member not found"}, 404

    return {"message": f"Role updated to {new_role}"}


@router.get("/teams/{team_id}/portfolios")
async def get_team_portfolios(request: Request, team_id: str):
    """Get all shared portfolios for a team."""
    engine = _get_team_engine(request)
    if engine is None:
        return {"portfolios": [], "total": 0}

    portfolios = engine.get_team_portfolios(team_id)
    return {
        "portfolios": [
            {
                "id": p.id,
                "name": p.name,
                "description": p.description,
                "total_value": p.total_value,
                "total_pnl": p.total_pnl,
                "risk_score": p.risk_score,
                "positions_count": p.positions_count,
                "created_by": p.created_by,
                "created_at": p.created_at,
            }
            for p in portfolios
        ],
        "total": len(portfolios),
    }


@router.post("/teams/{team_id}/portfolios")
async def create_shared_portfolio(request: Request, team_id: str):
    """Create a shared portfolio for a team."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    engine = _get_team_engine(request)
    if engine is None:
        return {"error": "Team collaboration engine not initialized"}, 503

    name = body.get("name")
    created_by = body.get("created_by", "anonymous")
    description = body.get("description", "")

    if not name:
        return {"error": "Portfolio name is required"}, 400

    portfolio = engine.create_shared_portfolio(
        team_id=team_id,
        name=name,
        created_by=created_by,
        description=description,
    )

    if not portfolio:
        return {"error": "Failed to create portfolio"}, 500

    return {
        "portfolio": {
            "id": portfolio.id,
            "name": portfolio.name,
            "description": portfolio.description,
            "created_by": portfolio.created_by,
            "created_at": portfolio.created_at,
        },
        "message": "Shared portfolio created",
    }


@router.get("/teams/{team_id}/sessions")
async def get_team_sessions(request: Request, team_id: str):
    """Get all active collaboration sessions for a team."""
    engine = _get_team_engine(request)
    if engine is None:
        return {"sessions": [], "total": 0}

    sessions = engine.get_team_sessions(team_id)
    return {
        "sessions": [
            {
                "id": s.id,
                "name": s.name,
                "strategy_type": s.strategy_type,
                "created_by": s.created_by,
                "participants": s.participants,
                "is_active": s.is_active,
                "created_at": s.created_at,
            }
            for s in sessions
        ],
        "total": len(sessions),
    }


@router.post("/teams/{team_id}/sessions")
async def create_session(request: Request, team_id: str):
    """Create a collaboration session."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    engine = _get_team_engine(request)
    if engine is None:
        return {"error": "Team collaboration engine not initialized"}, 503

    name = body.get("name")
    created_by = body.get("created_by", "anonymous")
    strategy_type = body.get("strategy_type", "")

    if not name:
        return {"error": "Session name is required"}, 400

    session = engine.create_session(
        team_id=team_id,
        name=name,
        created_by=created_by,
        strategy_type=strategy_type,
    )

    if not session:
        return {"error": "Failed to create session"}, 500

    return {
        "session": {
            "id": session.id,
            "name": session.name,
            "strategy_type": session.strategy_type,
            "created_by": session.created_by,
            "participants": session.participants,
            "created_at": session.created_at,
        },
        "message": "Collaboration session created",
    }


@router.post("/sessions/{session_id}/join")
async def join_session(request: Request, session_id: str):
    """Join a collaboration session."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    engine = _get_team_engine(request)
    if engine is None:
        return {"error": "Team collaboration engine not initialized"}, 503

    user_id = body.get("user_id", "anonymous")
    success = engine.join_session(session_id, user_id)
    if not success:
        return {"error": "Session not found or inactive"}, 404

    return {"message": "Joined session"}


@router.post("/sessions/{session_id}/leave")
async def leave_session(request: Request, session_id: str):
    """Leave a collaboration session."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    engine = _get_team_engine(request)
    if engine is None:
        return {"error": "Team collaboration engine not initialized"}, 503

    user_id = body.get("user_id", "anonymous")
    engine.leave_session(session_id, user_id)
    return {"message": "Left session"}


@router.get("/teams/sessions")
async def list_all_sessions(request: Request):
    """Get all collaboration sessions across teams."""
    engine = _get_team_engine(request)
    if engine is None:
        return {"sessions": [], "total": 0}

    sessions = engine.get_all_sessions() if hasattr(engine, 'get_all_sessions') else []
    return {
        "sessions": [
            {
                "id": s.id,
                "name": s.name,
                "team_id": s.team_id,
                "team_name": getattr(s, 'team_name', ''),
                "participant_count": s.participant_count,
                "status": s.status,
                "created_at": s.created_at,
            }
            for s in sessions
        ],
        "total": len(sessions),
    }


@router.get("/teams/status")
async def get_team_engine_status(request: Request):
    """Get team collaboration engine status."""
    engine = _get_team_engine(request)
    if engine is None:
        return {"status": "not_initialized"}

    status = engine.get_status()
    return {"status": "active", **status}
