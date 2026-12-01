"""
CLI tool for appointing the sole Administrator user in Retrio.
Creating or promoting a new admin automatically demotes any earlier admin(s) to standard 'user' role.

Usage:
    # Interactive mode (prompts for email, name, and masked password):
    python scripts/create_admin.py

    # Non-interactive / CI / automated setup:
    python scripts/create_admin.py --email admin@example.com --password "SecureAdmin123!" --name "System Administrator"

    # Promote an existing user to sole admin (demotes earlier admin to user):
    python scripts/create_admin.py --email existing_user@example.com --promote
"""

import sys
import argparse
import getpass
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db.session import is_db_connected, init_db
from core.users import get_user_by_email, create_user, set_user_role, get_current_admins
from core.projects import transfer_master_templates_to_admin


def create_or_promote_admin(email: str, password: str = "", name: str = "", promote: bool = False):
    email_clean = email.strip().lower()
    if not email_clean or "@" not in email_clean or "." not in email_clean:
        print(f"❌ Error: Invalid email address format: '{email}'", file=sys.stderr)
        sys.exit(1)

    db_ok = is_db_connected()
    db_status = "Connected (PostgreSQL)" if db_ok else "Disconnected (using local storage mirror)"
    print(f"[*] Database Status: {db_status}")
    if db_ok:
        init_db()

    prior_admins = [a["email"] for a in get_current_admins() if a.get("email", "").lower() != email_clean]
    if prior_admins:
        print(f"[*] Current admin(s) to be demoted to 'user': {', '.join(prior_admins)}")

    existing_user = get_user_by_email(email_clean)

    if existing_user:
        current_role = existing_user.get("role", "user")
        user_id = existing_user.get("id", "unknown")
        print(f"ℹ️ User '{email_clean}' already exists (ID: {user_id}, Current Role: {current_role}).")

        if current_role == "admin" and not prior_admins:
            transferred = transfer_master_templates_to_admin(user_id)
            if transferred:
                print(f"🔄 Transferred {transferred} Master Template project(s) to '{email_clean}'.")
            print(f"✔ User '{email_clean}' is already the sole Administrator. No role changes required.")
            return existing_user

        if current_role != "admin" and not promote:
            # Interactive prompt if running interactively
            if sys.stdin.isatty():
                confirm = input(f"Promote '{email_clean}' to sole Admin (demoting any other admins to user)? [y/N]: ").strip().lower()
                if confirm not in ("y", "yes"):
                    print("Operation cancelled. User role unchanged.")
                    return existing_user
            else:
                print("❌ User exists and is not an admin. Pass '--promote' to upgrade this user.", file=sys.stderr)
                sys.exit(1)

        updated = set_user_role(email_clean, "admin")
        if prior_admins:
            print(f"⬇️ Demoted previous admin(s) to 'user': {', '.join(prior_admins)}")
        print(f"🎉 '{email_clean}' is now the sole 'admin'!")
        return updated

    # Creating a new sole admin user
    if not password:
        if sys.stdin.isatty():
            while True:
                pwd1 = getpass.getpass("Enter password for new sole admin (min 6 chars): ")
                if len(pwd1) < 6:
                    print("❌ Password must be at least 6 characters long. Try again.")
                    continue
                pwd2 = getpass.getpass("Confirm password: ")
                if pwd1 != pwd2:
                    print("❌ Passwords do not match. Try again.")
                    continue
                password = pwd1
                break
        else:
            print("❌ Error: Password is required when creating a new admin user non-interactively.", file=sys.stderr)
            sys.exit(1)

    if len(password) < 6:
        print("❌ Error: Password must be at least 6 characters long.", file=sys.stderr)
        sys.exit(1)

    full_name = name.strip() if name else "System Administrator"

    new_user = create_user(
        email=email_clean,
        password=password,
        full_name=full_name,
        role="admin"
    )

    print("\n" + "=" * 60)
    print("🎉 Sole Administrator account appointed successfully!")
    print("=" * 60)
    print(f"  User ID:    {new_user.get('id')}")
    print(f"  Email:      {new_user.get('email')}")
    print(f"  Full Name:  {new_user.get('full_name')}")
    print(f"  Role:       {new_user.get('role')}")
    print(f"  Created At: {new_user.get('created_at')}")
    if prior_admins:
        print(f"  Demoted:    {', '.join(prior_admins)} -> user")
    print("=" * 60)
    print("You can now log in using POST /api/v1/auth/login or via the Retrio UI.\n")
    return new_user


def main():
    parser = argparse.ArgumentParser(
        description="Retrio CLI: Create a new Administrator user or promote an existing user to Admin."
    )
    parser.add_argument(
        "--email",
        type=str,
        default=None,
        help="Email address of the administrator account"
    )
    parser.add_argument(
        "--password",
        type=str,
        default=None,
        help="Password for the new admin account (optional: prompted securely if omitted)"
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Full name of the administrator (default: 'System Administrator')"
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Promote the specified user to 'admin' if the account already exists"
    )

    args = parser.parse_args()

    email = args.email
    if not email:
        if sys.stdin.isatty():
            email = input("Enter admin email address: ").strip()
        else:
            parser.print_help()
            sys.exit(1)

    create_or_promote_admin(
        email=email,
        password=args.password,
        name=args.name,
        promote=args.promote
    )


if __name__ == "__main__":
    main()
