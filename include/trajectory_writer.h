#ifndef SLOAM_TRAJECTORY_WRITER_H
#define SLOAM_TRAJECTORY_WRITER_H

#include <cstdio>
#include <memory>
#include <sstream>
#include <string>

namespace sloam {

// One stream per run. Exclusive creation protects prior trajectories, including
// when two launches request the same output at the same time.
class TrajectoryWriter {
public:
    bool open(const std::string& path) {
        file_.reset(std::fopen(path.c_str(), "wx"));
        return static_cast<bool>(file_);
    }

    template <class Odometry>
    bool append(const Odometry& odometry) {
        const auto& position = odometry.pose.pose.position;
        const auto& orientation = odometry.pose.pose.orientation;
        std::ostringstream row;
        row.setf(std::ios::fixed, std::ios::floatfield);
        row.precision(6);
        row << odometry.header.stamp << " "
            << position.x << " " << position.y << " " << position.z << " "
            << orientation.x << " " << orientation.y << " "
            << orientation.z << " " << orientation.w << "\n";
        return file_ && std::fputs(row.str().c_str(), file_.get()) >= 0
                     && std::fflush(file_.get()) == 0;
    }

private:
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_{nullptr, &std::fclose};
};

}  // namespace sloam

#endif
