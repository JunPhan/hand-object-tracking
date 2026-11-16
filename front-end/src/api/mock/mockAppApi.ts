// Browser-storage stand-in for accounts until the server checks them. It
// enforces the same rules a server would (permissions from
// domain/permissions.ts, account safety rules). Not security: anyone with
// devtools can edit localStorage. Cameras and clips live on the detection
// server (api/server/serverAppApi.ts), which asks requireSession() first.
import {
  can,
  MIN_PASSWORD_LENGTH,
  ROLES,
  USERNAME_PATTERN,
  type Permission,
} from '../../domain/permissions';
import type { NewUser, User, UserPatch } from '../../domain/types';
import type { AuthApi, UsersApi } from '../appApi';
import { readJson, removeKey, writeJson } from './localDb';

const USERS_KEY = 'anomaly.users';
const SESSIONS_KEY = 'anomaly.sessions'; // token -> user id (the "server" side)
const TOKEN_KEY = 'anomaly.session'; // this browser's token (the "client" side)

interface StoredUser extends User {
  salt: string;
  passwordHash: string;
}

// SHA-256 with a per-user salt: only so passwords aren't stored in plain text.
// The app server uses bcrypt.
async function hashPassword(password: string, salt: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(`${salt}:${password}`));
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

function newSalt(): string {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, '0')).join('');
}

function toUser(u: StoredUser): User {
  return {
    id: u.id,
    username: u.username,
    fullName: u.fullName,
    role: u.role,
    locked: u.locked,
    createdAt: u.createdAt,
  };
}

const readUsers = () => readJson<StoredUser[]>(USERS_KEY, []);
const writeUsers = (users: StoredUser[]) => writeJson(USERS_KEY, users);
const readSessions = () => readJson<Record<string, string>>(SESSIONS_KEY, {});

// First run gets admin / admin123 (plan §7.1).
let seeding: Promise<void> | null = null;
function ensureSeeded(): Promise<void> {
  seeding ??= (async () => {
    if (readUsers().length > 0) return;
    const salt = newSalt();
    writeUsers([
      {
        id: crypto.randomUUID(),
        username: 'admin',
        fullName: 'Administrator',
        role: 'admin',
        locked: false,
        createdAt: Date.now(),
        salt,
        passwordHash: await hashPassword('admin123', salt),
      },
    ]);
  })();
  return seeding;
}

function sessionUser(): StoredUser | null {
  const token = readJson<string | null>(TOKEN_KEY, null);
  const userId = token ? readSessions()[token] : undefined;
  const user = readUsers().find((u) => u.id === userId);
  return user && !user.locked ? user : null;
}

async function requireUser(permission?: Permission): Promise<StoredUser> {
  await ensureSeeded();
  const user = sessionUser();
  if (!user) throw new Error('Your session has ended. Sign in again.');
  if (permission && !can(user.role, permission)) {
    throw new Error("You don't have permission to do that.");
  }
  return user;
}

function checkPassword(password: string) {
  if (password.length < MIN_PASSWORD_LENGTH) {
    throw new Error(`Passwords need at least ${MIN_PASSWORD_LENGTH} characters.`);
  }
}

function isActiveAdmin(u: User) {
  return u.role === 'admin' && !u.locked;
}

function dropSessionsOf(userId: string) {
  const sessions = readSessions();
  for (const [token, id] of Object.entries(sessions)) if (id === userId) delete sessions[token];
  writeJson(SESSIONS_KEY, sessions);
}

export const mockAppApi: { auth: AuthApi; users: UsersApi } = {
  auth: {
    async login(username, password) {
      await ensureSeeded();
      const user = readUsers().find((u) => u.username === username.trim().toLowerCase());
      if (!user || (await hashPassword(password, user.salt)) !== user.passwordHash) {
        throw new Error('Wrong username or password.');
      }
      if (user.locked) throw new Error('This account is locked. Ask an admin to unlock it.');
      const token = crypto.randomUUID();
      writeJson(SESSIONS_KEY, { ...readSessions(), [token]: user.id });
      writeJson(TOKEN_KEY, token);
      return toUser(user);
    },

    async current() {
      await ensureSeeded();
      const user = sessionUser();
      return user ? toUser(user) : null;
    },

    async logout() {
      const token = readJson<string | null>(TOKEN_KEY, null);
      if (token) {
        const sessions = readSessions();
        delete sessions[token];
        writeJson(SESSIONS_KEY, sessions);
      }
      removeKey(TOKEN_KEY);
    },

    async changePassword(oldPassword, newPassword) {
      const me = await requireUser();
      if ((await hashPassword(oldPassword, me.salt)) !== me.passwordHash) {
        throw new Error('The current password is wrong.');
      }
      checkPassword(newPassword);
      const salt = newSalt();
      const passwordHash = await hashPassword(newPassword, salt);
      writeUsers(readUsers().map((u) => (u.id === me.id ? { ...u, salt, passwordHash } : u)));
    },
  },

  users: {
    async list() {
      await requireUser('users.manage');
      return readUsers()
        .sort((a, b) => a.createdAt - b.createdAt)
        .map(toUser);
    },

    async create(input: NewUser) {
      await requireUser('users.manage');
      const username = input.username.trim().toLowerCase();
      if (!USERNAME_PATTERN.test(username)) {
        throw new Error('Usernames are 3–32 characters: a–z, 0–9, dot, dash or underscore.');
      }
      const users = readUsers();
      if (users.some((u) => u.username === username)) throw new Error('That username is taken.');
      if (!ROLES.includes(input.role)) throw new Error('Pick a role.');
      checkPassword(input.password);
      const salt = newSalt();
      const user: StoredUser = {
        id: crypto.randomUUID(),
        username,
        fullName: input.fullName.trim(),
        role: input.role,
        locked: false,
        createdAt: Date.now(),
        salt,
        passwordHash: await hashPassword(input.password, salt),
      };
      writeUsers([...users, user]);
      return toUser(user);
    },

    async update(id: string, patch: UserPatch) {
      const me = await requireUser('users.manage');
      const users = readUsers();
      const target = users.find((u) => u.id === id);
      if (!target) throw new Error('That account no longer exists.');
      const next: StoredUser = {
        ...target,
        ...patch,
        fullName: (patch.fullName ?? target.fullName).trim(),
      };
      if (target.id === me.id && (next.role !== me.role || next.locked)) {
        throw new Error("You can't change your own role or lock yourself out.");
      }
      if (isActiveAdmin(target) && !isActiveAdmin(next) && users.filter(isActiveAdmin).length <= 1) {
        throw new Error('Keep at least one active admin.');
      }
      writeUsers(users.map((u) => (u.id === id ? next : u)));
      if (next.locked) dropSessionsOf(id);
      return toUser(next);
    },

    async resetPassword(id: string, newPassword: string) {
      await requireUser('users.manage');
      checkPassword(newPassword);
      const salt = newSalt();
      const passwordHash = await hashPassword(newPassword, salt);
      const users = readUsers();
      if (!users.some((u) => u.id === id)) throw new Error('That account no longer exists.');
      writeUsers(users.map((u) => (u.id === id ? { ...u, salt, passwordHash } : u)));
    },

    async remove(id: string) {
      const me = await requireUser('users.manage');
      if (id === me.id) throw new Error("You can't delete your own account.");
      const users = readUsers();
      const target = users.find((u) => u.id === id);
      if (!target) return;
      if (isActiveAdmin(target) && users.filter(isActiveAdmin).length <= 1) {
        throw new Error('Keep at least one active admin.');
      }
      writeUsers(users.filter((u) => u.id !== id));
      dropSessionsOf(id);
    },
  },
};

// For the server-backed APIs: the signed-in user, if they may do this.
export function requireSession(permission?: Permission): Promise<User> {
  return requireUser(permission).then(toUser);
}
