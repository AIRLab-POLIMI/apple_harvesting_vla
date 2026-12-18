"""Omniverse keyboard handler for the interactive teleop recorder.

``KeyboardControl`` subscribes to Isaac Sim's ``omni.appwindow`` keyboard events
and exposes them as plain boolean flags (``recording``, ``reset_world``,
``save_scene``, ...) that ``record_dataset.py`` polls each loop iteration. Use
this in windowed mode; in ``--headless`` runs there is no Omniverse UI to pump
events, so ``keyboard_stdin.StdinKeyboardControl`` is the drop-in replacement.
"""

import carb
import omni.appwindow
import omni.kit.app


class KeyboardControl:
    """
    Keyboard control for Isaac Sim teleop recording.

    Controls:
    - S: Start/Stop recording (saves episode on stop)
    - C: Cancel recording (discards episode)
    - R: Reset world (also cancels any ongoing recording)
    - T: Replay current scene (reset but keep same apple layout)
    - P: Save current scene for evaluation (only outside recording)
    - Q: Quit (finalize handled by main loop)
    """

    def __init__(self):
        self.reset_world = False
        self.recording = False
        self.cancelled = False
        self.quit = False
        self.save_scene = False
        self.replay_scene = False

        # Get the window to register keyboard callbacks
        self._window = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._window.get_keyboard()

        # Register keyboard callbacks
        self._sub_keyboard = self._input.subscribe_to_keyboard_events(
            self._keyboard, self._on_keyboard_event
        )

    def _on_keyboard_event(self, event, *args, **kwargs):
        """Keyboard event handler"""
        # Only process key press events
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name == "R":
                self.reset_world = True
                if self.recording:
                    self.cancel_recording()
                print("[INFO]: Reset world...")
                return True

            if event.input.name == "S":
                if self.recording:
                    self.stop_recording()
                    return True

                self.recording = True
                self.cancelled = False
                print("[INFO]: Started recording!")
                return True

            if event.input.name == "C":
                if self.recording:
                    self.cancel_recording()
                    return True

            if event.input.name == "T":
                if not self.recording:
                    self.replay_scene = True
                    self.reset_world = True
                    print("[INFO]: Replay scene requested (same apple layout).")
                else:
                    print("[INFO]: Stop recording first before replaying scene.")
                return True

            if event.input.name == "P":
                if not self.recording:
                    self.save_scene = True
                    print("[INFO]: Scene snapshot requested.")
                else:
                    print("[INFO]: Stop recording first before saving scene.")
                return True

            if event.input.name == "Q":
                self.quit = True
                print("[INFO]: Quit requested.")
                return True

        return False

    def cleanup(self):
        """Cleanup the keyboard interface"""
        if self._sub_keyboard:
            self._input.unsubscribe_to_keyboard_events(
                self._keyboard, self._sub_keyboard
            )
            self._sub_keyboard = None

    def stop_recording(self):
        """Stop recording and save the episode."""
        if self.recording:
            print("[INFO]: Stopped recording.")
            self.recording = False
            self.cancelled = False

    def cancel_recording(self):
        """Cancel recording and discard the episode."""
        if self.recording:
            print("[INFO]: Cancelled recording.")
            self.recording = False
            self.cancelled = True
