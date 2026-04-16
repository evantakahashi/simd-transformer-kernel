#include "skt/common.hpp"

#ifdef __APPLE__
#include <pthread.h>
#endif

namespace skt {

void hint_performance_core() {
#ifdef __APPLE__
    // QOS_CLASS_USER_INTERACTIVE is the strongest hint short of real-time.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

}  // namespace skt
