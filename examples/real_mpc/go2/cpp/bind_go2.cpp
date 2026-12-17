#include "elevation_map.hpp"
#include "walk_controller.hpp"

namespace ssqp
{
namespace python
{

// Visits the edge distance callback the controller holds, which is often a
// method of the object that owns the controller, so the garbage collector can
// free the two together
int walk_controller_tp_traverse(PyObject *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));

    if (!nb::inst_ready(self))
    {
        return 0;
    }

    Py_VISIT(
      nb::inst_ptr<go2::WalkController>(self)->get_edge_distance().ptr());
    return 0;
}

PyType_Slot walk_controller_slots[] = {
    { Py_tp_traverse, (void *)walk_controller_tp_traverse },
    {              0,                                   0 }
};

void bind_elevation_map(nb::module_ &m);

void bind_go2(nb::module_ &m)
{
    using go2::FlatVec;
    using go2::Mask;
    using go2::Model;
    using go2::NFEET;
    using go2::WalkController;

    // Python lists of foot names from stance masks and back
    auto names_of = [](const WalkController &self, const Mask mask)
    {
        nb::list out;
        for (int n = 0; n < NFEET; ++n)
        {
            if (go2::has(mask, n))
            {
                out.append(self.P.FOOT_NAMES[n]);
            }
        }
        return out;
    };
    auto mask_of = [](const WalkController &self, nb::handle names)
    {
        Mask mask = 0;
        for (nb::handle name : names)
        {
            const auto s = nb::cast<std::string>(name);
            for (int n = 0; n < NFEET; ++n)
            {
                if (self.P.FOOT_NAMES[n] == s)
                {
                    mask |= 1u << n;
                }
            }
        }
        return mask;
    };

    nb::class_<WalkController>(m,
                               "WalkController",
                               nb::type_slots(walk_controller_slots))
      .def(nb::init<nb::handle,
                    Model &,
                    Model &,
                    Model &,
                    const VecX &,
                    bool,
                    std::shared_ptr<model::terrain::Terrain>,
                    nb::object,
                    bool>(),
           nb::arg("dwm"),
           nb::arg("model"),
           nb::arg("filter_model"),
           nb::arg("torque_model"),
           nb::arg("init_config"),
           nb::arg("simulation"),
           nb::arg("terrain"),
           nb::arg("get_edge_distance").none(),
           nb::arg("use_map"),
           nb::keep_alive<1, 3>(),
           nb::keep_alive<1, 4>(),
           nb::keep_alive<1, 5>())
      .def(
        "update",
        [](WalkController &self,
           const Vec3     &v_cmd,
           double          dpad_x,
           double          dpad_y,
           const Vec3     &orientation,
           bool            jump,
           bool            switch_gait,
           const VecX     &config,
           const VecX     &vel,
           nb::handle      contacts,
           bool            forward_jump,
           double          dt)
        {
            std::optional<std::vector<bool>> c;
            if (!contacts.is_none())
            {
                std::vector<bool> v;
                for (nb::handle item : contacts)
                {
                    v.push_back(nb::cast<bool>(nb::bool_(item)));
                }
                c = v;
            }
            return self.update(v_cmd,
                               dpad_x,
                               dpad_y,
                               orientation,
                               jump,
                               switch_gait,
                               config,
                               vel,
                               c,
                               forward_jump,
                               dt);
        },
        nb::arg("v_cmd"),
        nb::arg("dpad_x"),
        nb::arg("dpad_y"),
        nb::arg("orientation"),
        nb::arg("jump"),
        nb::arg("switch_gait"),
        nb::arg("config"),
        nb::arg("vel"),
        nb::arg("contacts").none(),
        nb::arg("forward_jump"),
        nb::arg("dt"))
      .def("prepare_mpc_playback_plan",
           [names_of](WalkController &self, const FlatVec &x, const FlatVec &u)
           {
               const auto plan = self.prepare_mpc_playback_plan(x, u);
               nb::list   states, controls, stance;
               for (const auto &s : plan.states)
               {
                   states.append(nb::cast(s));
               }
               for (const auto &c : plan.controls)
               {
                   controls.append(nb::cast(c));
               }
               for (Mask mask : plan.stance)
               {
                   stance.append(names_of(self, mask));
               }
               return nb::make_tuple(states, controls, stance, plan.airborne);
           })
      .def("compute_joint_torque_commands",
           [mask_of](const WalkController &self,
                     nb::handle            commands,
                     double                elapsed,
                     const VecX           &config,
                     const VecX           &vel)
           {
               std::vector<VecX> states, controls;
               std::vector<Mask> stance;
               for (nb::handle s : commands[0])
               {
                   states.push_back(nb::cast<VecX>(s));
               }
               for (nb::handle c : commands[1])
               {
                   controls.push_back(nb::cast<VecX>(c));
               }
               for (nb::handle names : commands[2])
               {
                   stance.push_back(mask_of(self, names));
               }
               return self.compute_joint_torque_commands(states,
                                                         controls,
                                                         stance,
                                                         elapsed,
                                                         config,
                                                         vel);
           })
      .def("update_state_estimator",
           [](WalkController &self,
              const VecX     &config,
              const VecX     &vel,
              const Vec3     &acc,
              double          t)
           {
               const auto [x, R] =
                 self.update_state_estimator(config, vel, acc, t);
               return nb::make_tuple(x, R);
           })
      .def("flat_ground_height", &WalkController::get_flat_ground_height)
      .def("is_jump_active", &WalkController::is_jump_active)
      .def("get_stance_foot_mask", &WalkController::get_stance_foot_mask)
      .def("is_robot_lifted", &WalkController::is_robot_lifted)
      .def("is_lift_pending", &WalkController::is_lift_pending)
      .def("is_robot_set_down", &WalkController::is_robot_set_down)
      .def_prop_ro("stage", &WalkController::get_stage);

    nb::class_<go2::EdgeGrid>(m, "EdgeGrid")
      .def(nb::init<double>(), nb::arg("resolution"))
      .def("set",
           &go2::EdgeGrid::set,
           nb::arg("edges"),
           nb::arg("x0"),
           nb::arg("y0"))
      .def("clear", &go2::EdgeGrid::clear)
      .def("__call__", &go2::EdgeGrid::at, nb::arg("x"), nb::arg("y"));

    bind_elevation_map(m);
}

void bind_elevation_map(nb::module_ &m)
{
    using go2::BoolGrid;
    using go2::Grid;
    using go2::MapParams;
    using go2::Points;
    using go2::PoseHistory;
    using release = nb::call_guard<nb::gil_scoped_release>;

    nb::class_<MapParams>(m, "MapParams")
      .def(nb::init<nb::handle>(), nb::arg("em"));

    nb::class_<PoseHistory>(m, "PoseHistory")
      .def(nb::init<int>(), nb::arg("capacity") = 2000)
      .def("add_rows", &PoseHistory::add_rows, nb::arg("rows"))
      .def(
        "rows",
        [](const PoseHistory &self, long since)
        { return nb::make_tuple(self.rows(since), self.count); },
        nb::arg("since") = 0)
      .def_ro("count", &PoseHistory::count);

    nb::class_<go2::ElevationMap>(m, "ElevationMap")
      .def("grid",
           [](const go2::ElevationMap &self)
           {
               Grid   height, var;
               double x0, y0;
               self.grid(height, var, x0, y0);
               return nb::make_tuple(height, var, x0, y0);
           });

    nb::class_<go2::Mapper>(m, "Mapper")
      .def(nb::init<const MapParams &, PoseHistory &>(),
           nb::arg("params"),
           nb::arg("history"),
           nb::keep_alive<1, 2>(),
           nb::keep_alive<1, 3>())
      .def("add_sweep",
           &go2::Mapper::add_sweep,
           nb::arg("points"),
           nb::arg("times"),
           release())
      .def_prop_ro(
        "map",
        [](go2::Mapper &self) -> go2::ElevationMap & { return self.map; },
        nb::rv_policy::reference_internal)
      .def_prop_ro("stance_bottoms",
                   [](const go2::Mapper &self)
                   { return Points(self.stance_bottoms); })
      .def_ro("feet_since", &go2::Mapper::feet_since);

    m.def("fill_holes",
          &go2::fill_holes,
          nb::arg("height"),
          nb::arg("default") = 0.0,
          release());
    m.def("despeckle",
          &go2::despeckle,
          nb::arg("params"),
          nb::arg("height"),
          release());
    m.def("smooth",
          &go2::smooth,
          nb::arg("params"),
          nb::arg("height"),
          release());
    m.def("pin_to_feet",
          &go2::pin_to_feet,
          nb::arg("params"),
          nb::arg("height"),
          nb::arg("bottoms"),
          nb::arg("x0"),
          nb::arg("y0"),
          release());
    m.def("unseen", &go2::unseen, nb::arg("height"), release());
    m.def("edge_distance",
          &go2::edge_distance,
          nb::arg("params"),
          nb::arg("height"),
          nb::arg("unseen_cells"),
          release());
}

}
}
