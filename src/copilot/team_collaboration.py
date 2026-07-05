"""
Team Collaboration Engine
=========================
Phase 3: Commercial Platform — enables team-based trading with shared
portfolios, role-based access, and collaborative strategy development.

Key Concepts:
- Team: A group of users sharing resources
- TeamMember: A user with a role within a team
- SharedPortfolio: Portfolio visible to all team members
- CollaborationSession: Real-time collaborative strategy editing
"""

import logging
import random
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class TeamRole(Enum):
    """Roles within a team."""
    OWNER = "owner"
    ADMIN = "admin"
    TRADER = "trader"
    ANALYST = "analyst"
    VIEWER = "viewer"


class TeamPlan(Enum):
    """Team subscription tier."""
    FREE = "free"           # Up to 3 members
    PRO = "pro"             # Up to 10 members
    ENTERPRISE = "enterprise"  # Unlimited members


@dataclass
class Team:
    """A collaborative group of users."""
    id: str
    name: str
    description: str = ""
    plan: TeamPlan = TeamPlan.FREE
    owner_id: str = ""
    member_count: int = 1
    total_pnl: float = 0.0
    total_assets: float = 0.0
    is_active: bool = True
    created_at: str = ""
    updated_at: str = ""


@dataclass
class TeamMember:
    """A user who belongs to a team."""
    id: str
    team_id: str
    user_id: str
    user_name: str = ""
    user_email: str = ""
    role: TeamRole = TeamRole.VIEWER
    joined_at: str = ""
    last_active: str = ""
    contributed_pnl: float = 0.0
    is_active: bool = True


@dataclass
class SharedPortfolio:
    """A portfolio shared among team members."""
    id: str
    team_id: str
    name: str
    description: str = ""
    total_value: float = 0.0
    total_pnl: float = 0.0
    risk_score: float = 0.0
    positions_count: int = 0
    created_by: str = ""
    created_at: str = ""
    updated_at: str = ""


@dataclass
class CollaborationSession:
    """A real-time strategy editing session."""
    id: str
    team_id: str
    name: str
    strategy_type: str = ""
    created_by: str = ""
    participants: List[str] = field(default_factory=list)
    is_active: bool = True
    created_at: str = ""
    updated_at: str = ""


class TeamCollaborationEngine:
    """
    Manages teams, members, shared portfolios, and collaboration sessions.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._teams: Dict[str, Team] = {}
        self._members: Dict[str, TeamMember] = {}
        self._portfolios: Dict[str, SharedPortfolio] = {}
        self._sessions: Dict[str, CollaborationSession] = {}
        self._seed_data()

    def _seed_data(self):
        """Seed with sample team data."""
        now = datetime.utcnow().isoformat() + "Z"

        # Sample team
        team = Team(
            id="team-001",
            name="Alpha Quant Fund",
            description="Institutional-grade quantitative trading team",
            plan=TeamPlan.PRO,
            owner_id="user-001",
            member_count=5,
            total_pnl=125000.0,
            total_assets=2500000.0,
            created_at=now,
            updated_at=now,
        )
        self._teams[team.id] = team

        # Sample members
        members = [
            TeamMember(id="tm-001", team_id="team-001", user_id="user-001",
                       user_name="Alice Chen", user_email="alice@example.com",
                       role=TeamRole.OWNER, joined_at=now, last_active=now,
                       contributed_pnl=45000.0),
            TeamMember(id="tm-002", team_id="team-001", user_id="user-002",
                       user_name="Bob Smith", user_email="bob@example.com",
                       role=TeamRole.ADMIN, joined_at=now, last_active=now,
                       contributed_pnl=32000.0),
            TeamMember(id="tm-003", team_id="team-001", user_id="user-003",
                       user_name="Carol Davis", user_email="carol@example.com",
                       role=TeamRole.TRADER, joined_at=now, last_active=now,
                       contributed_pnl=28000.0),
            TeamMember(id="tm-004", team_id="team-001", user_id="user-004",
                       user_name="David Lee", user_email="david@example.com",
                       role=TeamRole.ANALYST, joined_at=now, last_active=now,
                       contributed_pnl=12000.0),
            TeamMember(id="tm-005", team_id="team-001", user_id="user-005",
                       user_name="Eve Wilson", user_email="eve@example.com",
                       role=TeamRole.VIEWER, joined_at=now, last_active=now,
                       contributed_pnl=8000.0),
        ]
        for m in members:
            self._members[m.id] = m

        # Sample shared portfolio
        portfolio = SharedPortfolio(
            id="spf-001",
            team_id="team-001",
            name="Alpha Core Portfolio",
            description="Main trading portfolio for Alpha Quant Fund",
            total_value=2500000.0,
            total_pnl=125000.0,
            risk_score=0.35,
            positions_count=12,
            created_by="user-001",
            created_at=now,
            updated_at=now,
        )
        self._portfolios[portfolio.id] = portfolio

    def create_team(
        self,
        name: str,
        owner_id: str,
        description: str = "",
        plan: str = "free",
    ) -> Optional[Team]:
        """Create a new team."""
        team_id = f"team-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"
        now = datetime.utcnow().isoformat() + "Z"

        team = Team(
            id=team_id,
            name=name,
            description=description,
            plan=TeamPlan(plan),
            owner_id=owner_id,
            member_count=1,
            created_at=now,
            updated_at=now,
        )
        self._teams[team_id] = team

        # Add owner as first member
        member = TeamMember(
            id=f"tm-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
            team_id=team_id,
            user_id=owner_id,
            user_name="Owner",
            role=TeamRole.OWNER,
            joined_at=now,
            last_active=now,
        )
        self._members[member.id] = member

        logger.info(f"Team created: {team_id} - {name}")
        return team

    def get_team(self, team_id: str) -> Optional[Team]:
        """Get a team by ID."""
        return self._teams.get(team_id)

    def get_user_teams(self, user_id: str) -> List[Team]:
        """Get all teams a user belongs to."""
        team_ids = set()
        for m in self._members.values():
            if m.user_id == user_id and m.is_active:
                team_ids.add(m.team_id)
        return [self._teams[tid] for tid in team_ids if tid in self._teams]

    def add_member(
        self,
        team_id: str,
        user_id: str,
        user_name: str,
        user_email: str,
        role: str = "viewer",
    ) -> Optional[TeamMember]:
        """Add a member to a team."""
        if team_id not in self._teams:
            return None

        # Check plan limits
        team = self._teams[team_id]
        current_members = sum(1 for m in self._members.values()
                              if m.team_id == team_id and m.is_active)
        limits = {TeamPlan.FREE: 3, TeamPlan.PRO: 10, TeamPlan.ENTERPRISE: 999}
        if current_members >= limits.get(team.plan, 3):
            logger.warning(f"Team {team_id} has reached member limit")
            return None

        now = datetime.utcnow().isoformat() + "Z"
        member = TeamMember(
            id=f"tm-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}-{random.randint(100, 999)}",
            team_id=team_id,
            user_id=user_id,
            user_name=user_name,
            user_email=user_email,
            role=TeamRole(role),
            joined_at=now,
            last_active=now,
        )
        self._members[member.id] = member
        team.member_count = current_members + 1
        logger.info(f"Member {user_id} added to team {team_id}")
        return member

    def remove_member(self, team_id: str, user_id: str) -> bool:
        """Remove a member from a team."""
        for m in self._members.values():
            if m.team_id == team_id and m.user_id == user_id:
                m.is_active = False
                team = self._teams.get(team_id)
                if team:
                    team.member_count = max(0, team.member_count - 1)
                return True
        return False

    def update_member_role(self, team_id: str, user_id: str, new_role: str) -> bool:
        """Update a member's role within a team."""
        for m in self._members.values():
            if m.team_id == team_id and m.user_id == user_id and m.is_active:
                m.role = TeamRole(new_role)
                return True
        return False

    def get_team_members(self, team_id: str) -> List[TeamMember]:
        """Get all active members of a team."""
        return [
            m for m in self._members.values()
            if m.team_id == team_id and m.is_active
        ]

    def create_shared_portfolio(
        self,
        team_id: str,
        name: str,
        created_by: str,
        description: str = "",
    ) -> Optional[SharedPortfolio]:
        """Create a shared portfolio for a team."""
        if team_id not in self._teams:
            return None

        now = datetime.utcnow().isoformat() + "Z"
        portfolio = SharedPortfolio(
            id=f"spf-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
            team_id=team_id,
            name=name,
            description=description,
            created_by=created_by,
            created_at=now,
            updated_at=now,
        )
        self._portfolios[portfolio.id] = portfolio
        return portfolio

    def get_team_portfolios(self, team_id: str) -> List[SharedPortfolio]:
        """Get all shared portfolios for a team."""
        return [
            p for p in self._portfolios.values()
            if p.team_id == team_id
        ]

    def create_session(
        self,
        team_id: str,
        name: str,
        created_by: str,
        strategy_type: str = "",
    ) -> Optional[CollaborationSession]:
        """Create a collaboration session."""
        if team_id not in self._teams:
            return None

        now = datetime.utcnow().isoformat() + "Z"
        session = CollaborationSession(
            id=f"cs-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
            team_id=team_id,
            name=name,
            strategy_type=strategy_type,
            created_by=created_by,
            participants=[created_by],
            created_at=now,
            updated_at=now,
        )
        self._sessions[session.id] = session
        return session

    def join_session(self, session_id: str, user_id: str) -> bool:
        """Join a collaboration session."""
        session = self._sessions.get(session_id)
        if not session or not session.is_active:
            return False
        if user_id not in session.participants:
            session.participants.append(user_id)
        return True

    def leave_session(self, session_id: str, user_id: str) -> bool:
        """Leave a collaboration session."""
        session = self._sessions.get(session_id)
        if not session:
            return False
        if user_id in session.participants:
            session.participants.remove(user_id)
        return True

    def get_team_sessions(self, team_id: str) -> List[CollaborationSession]:
        """Get all active collaboration sessions for a team."""
        return [
            s for s in self._sessions.values()
            if s.team_id == team_id and s.is_active
        ]

    def get_status(self) -> Dict[str, Any]:
        """Get engine status summary."""
        return {
            "total_teams": len(self._teams),
            "total_members": len(self._members),
            "total_portfolios": len(self._portfolios),
            "active_sessions": sum(1 for s in self._sessions.values() if s.is_active),
        }
