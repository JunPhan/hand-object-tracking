// The one permission table (plan §7.4). Menus, route guards, buttons and the
// mock API all read it, so a role behaves the same everywhere — and the same
// again once the real server enforces it.
import type { Role } from './types';

export type Permission =
  | 'monitor.view' // watch the camera wall (the cameras run on the server regardless)
  | 'clips.view'
  | 'clips.review'
  | 'clips.delete'
  | 'clips.audit' // read who opened, reviewed, deleted which clip
  | 'cameras.view'
  | 'cameras.manage' // add, edit, delete cameras
  | 'sensors.view'
  | 'sensors.manage' // add, edit, turn off, delete sensors
  | 'sensors.test' // "Trigger now" on a simulated sensor (demos)
  | 'users.manage'
  | 'notify.manage'; // who gets Telegram messages, and about what

const GRANTS: Record<Permission, readonly Role[]> = {
  'monitor.view': ['admin', 'operator', 'viewer'],
  'clips.view': ['admin', 'operator', 'viewer'],
  'clips.review': ['admin', 'operator'],
  'clips.delete': ['admin'],
  'clips.audit': ['admin'],
  'cameras.view': ['admin', 'operator', 'viewer'],
  'cameras.manage': ['admin'],
  'sensors.view': ['admin', 'operator', 'viewer'],
  'sensors.manage': ['admin'],
  'sensors.test': ['admin', 'operator'],
  'users.manage': ['admin'],
  'notify.manage': ['admin'],
};

export function can(role: Role | null | undefined, permission: Permission): boolean {
  return role != null && GRANTS[permission].includes(role);
}

export const ROLES: readonly Role[] = ['admin', 'operator', 'viewer'];

export const ROLE_LABEL: Record<Role, string> = {
  admin: 'Admin',
  operator: 'Operator',
  viewer: 'Viewer',
};

export const MIN_PASSWORD_LENGTH = 8;
export const USERNAME_PATTERN = /^[a-z0-9._-]{3,32}$/;
