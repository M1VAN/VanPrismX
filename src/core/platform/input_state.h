#pragma once

namespace vpx::core {

// Platform-agnostic per-frame input snapshot populated by core::Window (and UI capture flags in app/).
struct InputState {
    double cursorX = 0.0;
    double cursorY = 0.0;
    float scrollDeltaY = 0.0f;
    bool mouseLeft = false;
    bool mouseRight = false;
    bool mouseMiddle = false;
    bool keyW = false;
    bool keyA = false;
    bool keyS = false;
    bool keyD = false;
    bool keyQ = false;
    bool keyE = false;
    bool keySpace = false;
    bool keyShift = false;
    bool keyCtrl = false;
    bool uiWantsMouse = false;
    bool uiWantsKeyboard = false;
};

} // namespace vpx::core
