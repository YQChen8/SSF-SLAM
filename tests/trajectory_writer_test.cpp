#include "trajectory_writer.h"
#include <cassert>

struct TestOdometry {
    struct { double stamp; } header;
    struct {
        struct {
            struct { double x, y, z; } position;
            struct { double x, y, z, w; } orientation;
        } pose;
    } pose;
};

int main(int argc, char** argv) {
    assert(argc == 2);
    sloam::TrajectoryWriter writer;
    assert(writer.open(argv[1]));
    TestOdometry odometry{};
    odometry.header.stamp = 4.25;
    odometry.pose.pose.position = {1., 2., -3.};
    odometry.pose.pose.orientation = {0., 0., 0.6, 0.8};
    assert(writer.append(odometry));
    sloam::TrajectoryWriter second;
    assert(!second.open(argv[1]));
    odometry.header.stamp = 5.;
    assert(writer.append(odometry));
}
