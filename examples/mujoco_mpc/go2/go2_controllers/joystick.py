from inputs import get_gamepad
import math
import threading


class Controller:
    def __init__(self, stick_gate=0.0):
        # Share of a stick's full deflection, from its center, that commands
        # nothing, against stick drift. Past it the command grows from zero
        # to its full value
        self.stick_gate = stick_gate
        self.x = 128
        self.y = 128
        self.z = 128
        # -1 while the D-pad is held up, 1 while held down
        self.dpad_y = 0
        # -1 while the D-pad is held left, 1 while held right
        self.dpad_x = 0
        # Codes of the buttons currently held
        self.buttons = set()

        self._monitor_thread = threading.Thread(
            target=self._monitor_controller, args=()
        )
        self._monitor_thread.daemon = True
        self._monitor_thread.start()

    def read(
        self,
        max_vel_front=1.0,
        max_vel_back=0.75,
        max_vel_side=0.75,
        max_vel_yaw=0.75,
    ):
        vel_x = -self._deflection(self.x) * max_vel_side
        vel_y = -self._deflection(self.y)
        vel_z = -self._deflection(self.z) * max_vel_yaw

        if vel_y > 0.0:
            vel_y *= max_vel_front
        else:
            vel_y *= 2 / 3 * max_vel_back

        return [vel_y, vel_x, vel_z]

    def _deflection(self, value):
        # A stick axis's deflection from its center, between -1 and 1, with
        # the stick gate applied
        deflection = (value - 128) / 128
        past = max(abs(deflection) - self.stick_gate, 0.0)
        return math.copysign(past / (1.0 - self.stick_gate), deflection)

    def _monitor_controller(self):
        while True:
            events = get_gamepad()
            for event in events:
                if event.code == "ABS_Z":
                    self.z = event.state
                elif event.code == "ABS_Y":
                    self.y = event.state
                elif event.code == "ABS_X":
                    self.x = event.state
                elif event.code == "ABS_HAT0Y":
                    self.dpad_y = event.state
                elif event.code == "ABS_HAT0X":
                    self.dpad_x = event.state
                elif event.code.startswith("BTN_"):
                    if event.state:
                        self.buttons.add(event.code)
                    else:
                        self.buttons.discard(event.code)


if __name__ == "__main__":
    from time import sleep

    controller = Controller()

    while True:
        print("==============")
        print(controller.read())
        print(controller.buttons)
        print("==============")
        sleep(0.1)
