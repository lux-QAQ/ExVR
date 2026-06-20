// NVIDIA's nvAR proxy looks for this application-owned symbol when resolving
// nvARPose.dll. Keep it in the global namespace to match the proxy.
char* g_nvARSDKPath = nullptr;

