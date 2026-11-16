// Names of the webcams this browser can see, by deviceId. Only lists (no
// camera is switched on); names are blank until camera access was allowed
// once for this site.
export async function browserCameraLabels(): Promise<Record<string, string>> {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return Object.fromEntries(
      devices.filter((d) => d.kind === 'videoinput' && d.deviceId && d.label).map((d) => [d.deviceId, d.label]),
    );
  } catch {
    return {};
  }
}
