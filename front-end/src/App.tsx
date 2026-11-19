import { BrowserRouter, Route, Routes } from 'react-router';
import { AccountsPage } from './features/accounts/AccountsPage';
import { AppShell } from './features/app-shell/AppShell';
import { AuthProvider } from './features/auth/AuthProvider';
import { LoginPage } from './features/auth/LoginPage';
import { HomeRedirect, RequireAuth, RequirePermission } from './features/auth/RequireAuth';
import { CameraRegistryProvider } from './features/cameras/CameraRegistryProvider';
import { CamerasPage } from './features/cameras/CamerasPage';
import { ClipLibraryProvider } from './features/clips/ClipLibraryProvider';
import { ClipsPage } from './features/clips/ClipsPage';
import { LiveMonitorPage } from './features/live-monitor/LiveMonitorPage';
import { NotificationsPage } from './features/notifications/NotificationsPage';
import { WallProvider } from './features/live-monitor/WallProvider';
import { SensorProvider } from './features/sensors/SensorProvider';
import { SensorsPage } from './features/sensors/SensorsPage';

// Routes (plan §6). Cameras, their logs and the clip list sit above the pages,
// so the sidebar knows them on any page. The cameras themselves run on the
// server, page or no page.
function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route
            element={
              <RequireAuth>
                <CameraRegistryProvider>
                  <WallProvider>
                    <ClipLibraryProvider>
                      <SensorProvider>
                        <AppShell />
                      </SensorProvider>
                    </ClipLibraryProvider>
                  </WallProvider>
                </CameraRegistryProvider>
              </RequireAuth>
            }
          >
            <Route index element={<HomeRedirect />} />
            <Route
              path="monitor"
              element={
                <RequirePermission permission="monitor.view">
                  <LiveMonitorPage />
                </RequirePermission>
              }
            />
            <Route
              path="clips"
              element={
                <RequirePermission permission="clips.view">
                  <ClipsPage />
                </RequirePermission>
              }
            />
            <Route
              path="cameras"
              element={
                <RequirePermission permission="cameras.view">
                  <CamerasPage />
                </RequirePermission>
              }
            />
            <Route
              path="sensors"
              element={
                <RequirePermission permission="sensors.view">
                  <SensorsPage />
                </RequirePermission>
              }
            />
            <Route
              path="accounts"
              element={
                <RequirePermission permission="users.manage">
                  <AccountsPage />
                </RequirePermission>
              }
            />
            <Route
              path="notifications"
              element={
                <RequirePermission permission="notify.manage">
                  <NotificationsPage />
                </RequirePermission>
              }
            />
            <Route path="*" element={<HomeRedirect />} />
          </Route>
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  );
}

export default App;
