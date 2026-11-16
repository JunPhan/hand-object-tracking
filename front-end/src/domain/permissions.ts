// The one permission table (plan §7.4). Menus, route guards, buttons and the
// mock API all read it, so a role behaves the same everywhere — and the same
// again once the real server enforces it.
import type { Role } from './types';

export type Permission =
  | 'monitor.view' // watch the camera wall (the cameras run on the server regardless)
  | 'zones.edit' // draw surface / checkout zones: they change where items count as picked up
  | 'clips.view'
  | 'clips.review'
  | 'clips.delete'
  | 'cameras.view'
  | 'cameras.manage' // add, edit, delete cameras
  | 'sensors.view'
  | 'sensors.manage' // add, edit, turn off, delete sensors
  | 'sensors.test' // "Trigger now" on a simulated sensor (demos)
  | 'users.manage';

const GRANTS: Record<Permission, readonly Role[]> = {
  'monitor.view': ['admin', 'operator', 'viewer'],
  'zones.edit': ['admin', 'operator'],
  'clips.view': ['admin', 'operator', 'viewer'],
  'clips.review': ['admin', 'operator'],
  'clips.delete': ['admin'],
  'cameras.view': ['admin', 'operator', 'viewer'],
  'cameras.manage': ['admin'],
  'sensors.view': ['admin', 'operator', 'viewer'],
  'sensors.manage': ['admin'],
  'sensors.test': ['admin', 'operator'],
  'users.manage': ['admin'],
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
