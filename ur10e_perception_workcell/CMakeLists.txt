cmake_minimum_required(VERSION 3.8)
project(ur10e_perception_workcell)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY urdf launch worlds config srdf scripts models meshes
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/perception_pick_and_place.py
    scripts/foundationpose_pick_and_place.py
    scripts/foundationpose_server.py
    scripts/megapose_server.py
    scripts/tracking_reid_experiment.py
    scripts/cadless_sam2_fp_server.py
    scripts/cadless_experiment.py
    scripts/qwen_vl_server.py
    scripts/vlm_cadless_pick_and_place.py
    scripts/generate_cadless_test_models.py
    scripts/publish_planning_scene.py
    scripts/spawn_random_cube.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
