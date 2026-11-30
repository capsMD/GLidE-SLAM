/*
 * GLidE-SLAM - GL-accelerated Indirect-Direct Embedded SLAM
 * Copyright (c) 2025 Carlos Pinheiro / University of Konstanz
 *
 * This file is part of GLidE-SLAM, released under the GNU General Public
 * License version 3. See LICENSE for the full license text.
 *
 * Please cite: Carlos A. Pinheiro de Sousa, Heiko Hamann, and Oliver Deussen,
 * GLidE-SLAM: GL-Accelerated Indirect-Direct Embedded SLAM, IROS 2026.
 * Paper: https://arxiv.org/abs/2607.16897
 */

#ifndef GPU_ENGINE
#define GPU_ENGINE

//system
#include <vector>
#include <map>
#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <memory>
#include <thread>
#include <chrono>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <map>
#include <cmath>
#include <algorithm>

//other
#include <glad/glad.h>
#include <SDL2/SDL.h>
#include <SDL2/SDL_syswm.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <GLES3/gl3.h>
#include <GLES3/gl3ext.h>

// Undefine 'Success' macro if defined
#ifdef Success
#undef Success
#endif
#ifdef Status
#undef Status
#endif

//OpenCV
#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>

//maths library
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

//ORB-SLAM2
#include "Map.h"
#include "System.h"


//Own
#include "GLideSettings.h"
#include "TrackType.h"

#ifndef GLIDE_DEBUG_GL_ERRORS
#define GLIDE_DEBUG_GL_ERRORS 1
#endif

#ifndef GLIDE_DEBUG_DIRECT_TRACKING
#define GLIDE_DEBUG_DIRECT_TRACKING 1
#endif

namespace ORB_SLAM2
{
    class System;
}

static const char *eglGetErrorString(EGLint error)
{
    switch (error)
    {
        case EGL_SUCCESS:
            return "EGL_SUCCESS: No error";
        case EGL_NOT_INITIALIZED:
            return "EGL_NOT_INITIALIZED: EGL is not initialized";
        case EGL_BAD_ACCESS:
            return "EGL_BAD_ACCESS: EGL cannot access a requested resource";
        case EGL_BAD_ALLOC:
            return "EGL_BAD_ALLOC: EGL failed to allocate resources";
        case EGL_BAD_ATTRIBUTE:
            return "EGL_BAD_ATTRIBUTE: Unrecognized attribute or attribute value";
        case EGL_BAD_CONTEXT:
            return "EGL_BAD_CONTEXT: An EGLContext argument does not name a valid EGL rendering context";
        case EGL_BAD_CONFIG:
            return "EGL_BAD_CONFIG: An EGLConfig argument does not name a valid EGL frame buffer configuration";
        case EGL_BAD_DISPLAY:
            return "EGL_BAD_DISPLAY: An EGLDisplay argument does not name a valid EGL display connection";
        case EGL_BAD_SURFACE:
            return "EGL_BAD_SURFACE: An EGLSurface argument does not name a valid EGL drawing surface";
        case EGL_BAD_MATCH:
            return
                    "EGL_BAD_MATCH: Arguments are inconsistent (for example, a context requires buffers not supplied by a surface)";
        case EGL_BAD_PARAMETER:
            return "EGL_BAD_PARAMETER: One or more argument values are invalid";
        case EGL_BAD_NATIVE_PIXMAP:
            return "EGL_BAD_NATIVE_PIXMAP: An EGLNativePixmapType argument does not refer to a valid native pixmap";
        case EGL_BAD_NATIVE_WINDOW:
            return "EGL_BAD_NATIVE_WINDOW: An EGLNativeWindowType argument does not refer to a valid native window";
        case EGL_CONTEXT_LOST:
            return "EGL_CONTEXT_LOST: A power management event has occurred";
        default:
            return "Unknown EGL error code";
    }
}

enum class EventTypes
{
    Empty = 0,
    WindowClose,
    WindowResize,
    WindowFocus,
    WindowLostFocus,
    WindowMoved,
    AppTick,
    AppUpdate,
    AppRender,
    KeyPressed,
    KeyReleased,
    MousePressed,
    MouseReleased,
    MouseMoved,
    MouseScrolled,
    GUIUpdate,
    MapUpdate
};

struct ColorPallete
{
    ColorPallete()
    {

        colors = {
            glm::vec3(1.0f, 1.0f, 1.0f),
            glm::vec3(1.0f, 0.9f, 0.0f),
            glm::vec3(1.0f, 0.35f, 0.0f),
            glm::vec3(1.0f, 0.0f, 0.0f),
            glm::vec3(0.15f, 0.15f, 0.15f)
        };
        interPoints = {0.0f, 0.35f, 0.450f, 0.7f, 0.95f};
    }

    std::vector<glm::vec3> colors;
    std::vector<float> interPoints;
    uint32_t maxAge{1000};
};

namespace UIEvents
{
    class UIEvent
    {
    public:
        UIEvent(const std::string &name, const EventTypes &event) : m_name(name), m_eventType(event)
        {
        }

        virtual void setName(const std::string &name) { m_name = name; }
        virtual void setType(const EventTypes &type) { m_eventType = type; }
        virtual const std::string &getName() { return m_name; }
        virtual const EventTypes &getType() const { return m_eventType; }

        virtual const std::string toString() const = 0;

    protected:
        std::string m_name;
        EventTypes m_eventType;
    };

    class MouseButtonPressedUIEvent : public UIEvent
    {
    public:
        MouseButtonPressedUIEvent(const int button, const bool action) : m_button(button), m_action(action),
                                                                         UIEvent("MouseButtonPressed",
                                                                             EventTypes::MousePressed)
        {
        }

        int getButton() const { return m_button; }
        bool getAction() const { return m_action; }

        const std::string toString() const override
        {
            std::stringstream ss;
            ss << m_name << " button: " << std::to_string(m_button) << " action: " << std::to_string(m_action);
            return ss.str();
        }

    private:
        int m_button;
        bool m_action;
    };

    class MouseButtonReleasedUIEvent : public UIEvent
    {
    public:
        MouseButtonReleasedUIEvent(const int button, const bool action) : m_button(button), m_action(action),
                                                                          UIEvent("MouseButtonPressed",
                                                                              EventTypes::MouseReleased)
        {
        }

        int getButton() const { return m_button; }
        bool getAction() const { return m_action; }

        const std::string toString() const override
        {
            std::stringstream ss;
            ss << m_name << " button: " << std::to_string(m_button) << " action: " << std::to_string(m_action);
            return ss.str();
        }

    private:
        int m_button;
        bool m_action;
    };

    class MouseWheelUIEvent : public UIEvent
    {
    public:
        MouseWheelUIEvent(const int wheel) : m_wheel(wheel), UIEvent("MouseWheel", EventTypes::MouseScrolled)
        {
        }

        int getWheel() const { return m_wheel; }

        const std::string toString() const override
        {
            std::stringstream ss;
            ss << m_name << " wheel: " << std::to_string(m_wheel);
            return ss.str();
        }

    private:
        int m_wheel;
    };

    class MouseMovedUIEvent : public UIEvent
    {
    public:
        MouseMovedUIEvent(const float x, const float y) : m_x(x), m_y(y), UIEvent("MouseMoved", EventTypes::MouseMoved)
        {
        }

        float getX() const { return m_x; }
        float getY() const { return m_y; }

        const std::string toString() const override
        {
            std::stringstream ss;
            ss << m_name << " x: " << m_x << " y: " << m_y;
            return ss.str();
        }

    private:
        float m_x;
        float m_y;
    };

    class WindowResizeUIEvent : public UIEvent
    {
    public:
        WindowResizeUIEvent(const float x, const float y) : m_width(x), m_height(y),
                                                            UIEvent("WindowResize", EventTypes::WindowResize)
        {
        }

        const std::string toString() const override
        {
            std::stringstream ss;
            ss << m_name << " width: " << m_width << " height: " << m_height;
            return ss.str();
        }

    private:
        float m_width;
        float m_height;
    };

    class WindowCloseUIEvent : public UIEvent
    {
    public:
        WindowCloseUIEvent() : UIEvent("WindowClose", EventTypes::WindowClose)
        {
        }

        const std::string toString() const override
        {
            std::stringstream ss;
            ss << m_name;
            return ss.str();
        }
    };

    class KeyPressUIEvent : public UIEvent
    {
    public:
        KeyPressUIEvent(const int key, const int action) : m_key(key), m_action(action),
                                                           UIEvent("KeyPress", EventTypes::KeyPressed)
        {
        }

        const int getKey() const { return m_key; }
        const int getAction() const { return m_action; }

        const std::string toString() const override
        {
            std::stringstream ss;
            ss << m_name << " key: " << m_key;
            return ss.str();
        }

    private:
        int m_key;
        int m_action;
    };

    class KeyReleaseUIEvent : public UIEvent
    {
    public:
        KeyReleaseUIEvent(const int key, const int action) : m_key(key), m_action(action),
                                                             UIEvent("KeyRelease", EventTypes::KeyReleased)
        {
        }

        const int getKey() const { return m_key; }
        const int getAction() const { return m_action; }

        const std::string toString() const override
        {
            std::stringstream ss;
            ss << m_name << " key: " << m_key;
            return ss.str();
        }

    private:
        int m_key;
        int m_action;
    };

    class UIEventManager
    {
    public:
        void subscribe(const EventTypes &event, std::function<void(const UIEvent &)> callback)
        {
            m_subscribers[event] = callback;
        }

        void post(const UIEvent &event)
        {
            EventTypes eventType = event.getType();
            if (m_subscribers.find(eventType) == m_subscribers.end())
                return;
            auto func = m_subscribers.find(eventType);
            func->second(event);
        }

    private:
        std::map<EventTypes, std::function<void(const UIEvent &)> > m_subscribers;
    };
};

class ViewerUtil final
{
public:
    // Conversion utilities for OpenGL
    static void convertToGL(const std::vector<glm::vec3> &points, std::vector<GLfloat> &glPoints);

    static void convertToGL(const std::vector<glm::vec2> &points, std::vector<GLfloat> &glPoints);

    // Translation and Orientation Conversion
    inline static glm::vec3 convertTranslation(const glm::vec3 &t, const glm::vec3 &v)
    {
        glm::mat3 M(0.0f);
        M[0][std::abs(v[0]) - 1] = (v[0] < 0) ? -1 : 1;
        M[1][std::abs(v[1]) - 1] = (v[1] < 0) ? -1 : 1;
        M[2][std::abs(v[2]) - 1] = (v[2] < 0) ? -1 : 1;
        return M * t;
    }

    inline static glm::mat3 convertOrientation(const glm::mat3 &R, const glm::vec3 &v)
    {
        glm::mat3 M(0.0f);
        M[0][std::abs(v[0]) - 1] = (v[0] < 0) ? -1 : 1;
        M[1][std::abs(v[1]) - 1] = (v[1] < 0) ? -1 : 1;
        M[2][std::abs(v[2]) - 1] = (v[2] < 0) ? -1 : 1;
        return R * glm::transpose(M);
    }

    struct Quaternion
    {
        float x, y, z, w;

        Quaternion(float _x, float _y, float _z, float _w)
            : x(_x), y(_y), z(_z), w(_w)
        {
        }

        // Conjugate of the quaternion
        static Quaternion conjugate(float _x, float _y, float _z, float _w)
        {
            return Quaternion(-_x, -_y, -_z, _w);
        }

        // Normalize the quaternion
        Quaternion normalize() const
        {
            float mag = std::sqrt(w * w + x * x + y * y + z * z);
            return Quaternion(x / mag, y / mag, z / mag, w / mag);
        }

        // Quaternion multiplication (Quaternion * Quaternion)
        Quaternion operator*(const Quaternion &r) const
        {
            return Quaternion(
                (w * r.x) + (x * r.w) + (y * r.z) - (z * r.y),
                (w * r.y) + (y * r.w) + (z * r.x) - (x * r.z),
                (w * r.z) + (z * r.w) + (x * r.y) - (y * r.x),
                (w * r.w) - (x * r.x) - (y * r.y) - (z * r.z)
            );
        }

        // Quaternion-vector multiplication (Quaternion * glm::vec3)
        Quaternion operator*(const glm::vec3 &v) const
        {
            return Quaternion(
                (w * v.x) + (y * v.z) - (z * v.y),
                (w * v.y) + (z * v.x) - (x * v.z),
                (w * v.z) + (x * v.y) - (y * v.x),
                -(x * v.x) - (y * v.y) - (z * v.z)
            );
        }
    };

    // Function to rotate a vector by an angle around an axis using quaternions
    inline static glm::vec3 rotateAngleAxis(const glm::vec3 &vector, float angle, const glm::vec3 &axis)
    {
        float halfSinAngle = std::sin(angle / 2.0f);
        Quaternion rotationQ(axis.x * halfSinAngle, axis.y * halfSinAngle, axis.z * halfSinAngle,
                             std::cos(angle / 2.0f));
        Quaternion conjugateQ = Quaternion::conjugate(rotationQ.x, rotationQ.y, rotationQ.z, rotationQ.w);

        Quaternion result = rotationQ * vector * conjugateQ;
        return glm::vec3(result.x, result.y, result.z);
    }

    // Smooth step function
    inline static float smoothStep(float x, float l0, float l1)
    {
        x = (x < l0) ? l0 : x;
        x = (x > l1) ? l1 : x;
        x = (x - l0) / (l1 - l0); // Normalize x to range [0, 1]
        return x * x * (3 - 2 * x); // Apply smooth step formula
    }

    inline static float getFPS(std::deque<float> &timeFrames, float dt, const int N)
    {
        timeFrames.push_back(dt);
        if (timeFrames.size() > N) timeFrames.pop_front();

        float totalFramesTime = 0.0f;
        for (size_t i = 0; i < timeFrames.size(); i++)
            totalFramesTime += timeFrames[i];
        return ((float) timeFrames.size() / totalFramesTime);
    }

private:
    // Prevent instantiation and copying
    ViewerUtil() = delete;

    ViewerUtil &operator=(const ViewerUtil &) = delete;

    ViewerUtil(const ViewerUtil &) = delete;
};

class Shader
{
public:
    Shader()
    {
    }

    ~Shader()
    {
    }

    //not allowed copies
    Shader(const Shader &) = delete;

    Shader &operator =(const Shader &) = delete;

    void use()
    {
        if (m_shaderProgram > 0 && m_isLinked)
            glUseProgram(m_shaderProgram);
    }

    bool link();

    bool compile(GLenum shaderType, const std::string &shaderFile);

    int getHandle() const { return m_shaderProgram; }

    bool setHandle(GLuint handle);

    bool isLinked() const { return m_isLinked; }

    void setUniform(const char *name, const glm::mat4 &m);

    void setUniform(const char *name, const glm::vec2 &v);

    void setUniform(const char *name, const glm::vec3 &v);

    void setUniform(const char *name, float val);

    void setUniform(const char *name, int val);

    void setShaderName(const std::string name) { m_shaderName = name; };

private:
    int getUniformLocation(const char *name);

    void detachAndDeleteShaders();

    static std::string readFile(const std::string &path);

    void findUniformLocations();

    void findAttributeLocations();

private:
    GLuint m_shaderProgram;
    std::vector<GLuint> m_compiledShaders;
    std::map<std::string, GLuint> m_uniformLocations;
    std::map<std::string, GLuint> m_attributeLocations;
    bool m_isLinked{false};
    std::string m_shaderName{""};
};

class Canvas
{
public:
    Canvas(const int width, const int height, bool useOwnTexture) : m_width(width), m_height(height),
                                                                    m_useOwnTexture(useOwnTexture)
    {
        initialize(m_useOwnTexture);
    }

    ~Canvas() { deleteBuffers(); }

    void update();

    void updateImage(const cv::Mat &image);

    void render() const;

    void renderTexture() const;

    void renderTexture(GLuint texture) const;

private:
    void initialize(bool);

    void bindTexture();

    void initializeBuffers(std::vector<GLfloat> *glPoints, std::vector<GLuint> *indices,
                           std::vector<GLfloat> *texCoords);

    void deleteBuffers();

private:
    GLuint m_vao;
    GLuint m_vbo;
    std::vector<GLuint> m_buffers;
    GLuint m_N;
    cv::Mat m_image;
    GLuint m_texture;

    bool m_useOwnTexture;
    int m_width{64};
    int m_height{64};
};

class GraphicPrimitive
{
public:
    GraphicPrimitive()
    {
    }

    GraphicPrimitive(const glm::mat4 &pose) : m_pose(pose)
    {
    }

    virtual ~GraphicPrimitive()
    {
    }

    virtual void render() const;

    void setTransform(const glm::mat4 &newPose)
    {
    }

    void setScale(const float v) { m_scale = v; }
    const float getScale(void) const { return m_scale; }
    const glm::mat4 &getPose(void) const { return m_pose; }

    void setPose(const glm::mat4 &pose)
    {
        m_pose = pose;
        m_t = glm::vec3(pose[3]);
    }

    const glm::vec3 &getPosition(void) const { return m_t; }

    virtual void deleteBuffers();

    virtual void initializeEmptyBuffer();

    void clear() { deleteBuffers(); }

    void loadPoints(const std::vector<glm::vec3> &points);

    GLuint getN() const { return m_N; }

protected:
    virtual void initializeBuffers(std::vector<GLfloat> *points);

    virtual void initializeBuffers(std::vector<GLfloat> *glPoints, std::vector<GLfloat> *glpointsColors);

    virtual void initializeBuffers(const std::vector<GLfloat> *points, const std::vector<GLuint> *indices);

    virtual void updateBuffer(const std::vector<GLfloat> *points);

    virtual void updateBuffer(const std::vector<GLfloat> *points, const std::vector<GLfloat> *colorPoints);

    virtual void loadPoints(const std::vector<glm::vec3> &points, const std::vector<glm::vec3> &pointsColor);

protected:
    GLsizei m_N;
    GLuint m_vao;
    GLuint m_vbo;
    std::vector<GLuint> m_buffers;
    glm::mat4 m_pose;
    glm::mat3 m_R;
    glm::vec3 m_t;

private:
    virtual void initialize();

private:
    float m_scale{1.0f};
};

class Lines2D : public GraphicPrimitive
{
public:
    //update points as pair of points for each line
    void updatePoints(const std::vector<glm::vec3> &points);

    void render() const override;

private:
    bool m_isInitialized{false};
};

class SquareGizmo : public GraphicPrimitive
{
public:
    void initialize() override;

private:
    uint32_t m_ID{0};
    char m_size{2};
};

class AxisGizmo : public GraphicPrimitive
{
public:
    AxisGizmo() { initialize(); };

private:
    void initialize() override;
};

class FrameGizmo : public GraphicPrimitive
{
public:
    FrameGizmo()
    {
    };

    FrameGizmo(const char frameType) : m_frameType(frameType)
    {
    };

    FrameGizmo(const char frameType, const glm::mat4 &pose, uint32_t id) : GraphicPrimitive(pose),
                                                                           m_frameType(frameType), m_ID(id)
    {
    };

    void renderAxisGizmos() const;

    void setParentNode(FrameGizmo *f);

    FrameGizmo *getParentNode(void) const { return m_parent; }
    void removeParentNode(void) { m_parent = nullptr; }

    void initialize() override;
public:
    uint32_t m_age{0};
    glm::vec3 m_color{1.0f, 1.0f, 1.0f};
private:
    char m_frameType{0};
    uint32_t m_ID{0};
    AxisGizmo m_axisGizmo;
    FrameGizmo *m_parent{nullptr};

};

class PathGizmo : public GraphicPrimitive
{
public:
    void updatePoints(const std::vector<glm::vec3> &points);

    void render() const override;

private:
    bool m_isInitialized{false};
};

class TrailGizmo : public GraphicPrimitive
{
public:
    TrailGizmo()
    {
    }

    ~TrailGizmo()
    {
    }

    void render() const override;
};

class PointCloud : public GraphicPrimitive
{
public:
    ~PointCloud() { deleteBuffers(); }

    void loadPoints(const std::vector<glm::vec3> &points);

    void updatePoints(const std::vector<glm::vec3> &points);

    void updatePoints(const std::vector<glm::vec3> &points, const std::vector<glm::vec3> &pointsColor);

    void render() const override;

    void initializeEmptyBuffer() override;

    void setColor(const glm::vec3 color) { m_color = color; }
    const glm::vec3 getColor(void) const { return m_color; }

private:
    glm::vec3 m_color{1.0f, 1.0f, 1.0f};
};

class Camera
{
public:
    Camera(float width, float height, const glm::vec3 pos, const glm::vec3 target, const glm::vec3 up)
        : m_width(width), m_height(height), m_forward(target), m_up(up)
    {
        m_position = pos;
        initialize();
    }


    void onLook(int x, int y);

    void onMove(int key, int mode);

    void onZoom(int dir) { m_zoom = dir; }
    void setTarget(const glm::mat4 &t) { m_target = t; }

    const glm::mat4 &getViewMatrix()
    {
        setTransform();
        return m_viewMatrix;
    }

    const glm::mat4 &getProjectionMatrix()
    {
        setTransform();
        return m_projectionMatrix;
    }

    const glm::mat4 &getViewProjectionMatrix()
    {
        setTransform();
        m_viewProjectionMatrix = m_viewMatrix * m_projectionMatrix;
        return m_viewProjectionMatrix;
    }

    void update(float t);

    bool isFollowing() const { return m_follow; }

    void setFollow(bool follow, const float distance, const float height)
    {
        m_follow = follow;
        m_followDistance = distance;
        m_followHeight = height;
    }

private:
    void updateMove(float t);

    void follow();

    void setTransform();

    void setProjectionTransform();

    void setPosition(const glm::vec3 &pos) { m_position = pos; };

    void initialize();

private:
    uint8_t m_keyMap{0};
    int m_zoom{0};

    glm::vec3 m_right;
    glm::vec3 m_up;
    glm::vec3 m_forward;

    float m_horAngle{0.0f};
    float m_verAngle{0.0f};
    float m_minMaxVerAngle{-85};

    int m_mouseX{0};
    int m_mouseY{0};

    float m_dx{0};
    float m_dy{0};
    float m_sdx{0.0f};
    float m_sdy{0.0f};

    float m_horSensitivity{1.0f};
    float m_verSensitivity{1.0f};
    float m_stepSensitivity{0.5f};
    float m_maxVerAngle{-85.0f};

    bool m_isInitialized{false};

    bool m_follow{false};
    glm::mat4 m_target;
    float m_followDistance{1.0f};
    float m_followHeight{1.0f};

    glm::mat4 m_viewMatrix;
    glm::mat4 m_projectionMatrix;
    glm::mat4 m_viewProjectionMatrix;

    glm::mat4 m_transform;
    glm::vec3 m_position;
    glm::mat3 m_orientation;

    int m_xPos{100};
    int m_yPos{100};
    int m_width{640};
    int m_height{480};

    float m_fov{60.0f};
    float m_ar{1.0f};
    float m_near{0.1f};
    float m_far{100.0f};

    struct
    {
        float vForward{0.0f};
        float vSide{0.0f};
        float iForward{0.5f};
        float iSide{0.5f};
        float iZoom{10.0f};
        float stopSpeed{0.05f};
        float deacceleration{0.8f};
    } m_motion;
};

using namespace UIEvents;

class GuiWindow
{
public:
    GuiWindow();

    GuiWindow(int x, int y, int width, int height, const std::string &title);

    GuiWindow(int x, int y, int width, int height, const std::string &title, bool hidden);

    GuiWindow(int x, int y, int width, int height, const std::string &title, EGLContext otherContext,
              EGLDisplay otherDisplay, EGLConfig otherConfig);

    GuiWindow(int x, int y, int width, int height,
              const std::string &title,
              EGLContext otherContext,
              EGLDisplay otherDisplay,
              EGLConfig otherConfig,
              bool createNewContext);

    ~GuiWindow();

    static GuiWindow *createWindow();

    static GuiWindow *createWindow(int x, int y, int width, int height, const std::string &title);

    static GuiWindow *createWindow(int x, int y, int w, int h, const std::string &title, bool hidden);

    static GuiWindow *createWindow(int x, int y, int width, int height, const std::string &title,
                                   EGLContext otherContext, EGLDisplay otherDisplay, EGLConfig otherConfig);

    static GuiWindow *createSharedSurfaceWindow(int x, int y, int width, int height,
                                                const std::string &title,
                                                EGLContext existingContext,
                                                EGLDisplay existingDisplay,
                                                EGLConfig existingConfig);

#ifdef USE_EGL_SDL
    EGLDisplay getDisplay() const { return m_eglDisplay; }
    EGLConfig getConfig() const { return m_eglConfig; }
    EGLContext getContext() const { return m_eglContext; }
    EGLSurface getSurface() const { return m_eglSurface; }
    SDL_Window *getWindow() const { return m_window; }

    bool setDisplay(EGLDisplay display) { m_eglDisplay = display; };
    bool setConfig(EGLConfig config) { m_eglConfig = config; };
#else
    GLFWwindow *Getwindow() const { return m_windowGLFW; }
#endif

    bool initializeWindow(EGLContext sharedContext);

    bool initializeWindowShared(EGLContext sharedContext, EGLDisplay sharedDisplay, EGLConfig sharedConfig);

    bool initializeWindowSurfaceOnly(EGLContext existingContext,
                                     EGLDisplay existingDisplay,
                                     EGLConfig existingConfig);

    void setUICallBacks();

    void setEventCallback(const std::function<void(const UIEvent &)> &callback) { m_windowData.callback = callback; }

    void onUpdateWindow();

    void printVersions();

    void exit();

private:
    void cleanup();

public:
    struct WindowData
    {
        int col;
        int row;
        std::function<void(UIEvent &)> callback;
    };

private:
    WindowData m_windowData;
    bool m_ownsContext = true;
    bool m_hidden{false};
    int m_displayIndex;
    int m_xOffset;
    int m_yOffset;
    int m_width;
    int m_height;
    std::string m_title;

    //if using EGL+SDL
    SDL_Window *m_window{nullptr};

    EGLDisplay m_eglDisplay;
    EGLConfig m_eglConfig;
    EGLContext m_eglContext;
    EGLSurface m_eglSurface;
};

class TextRenderer
{
public:
    TextRenderer(const int width, const int height, const std::string &s) : m_text(s), m_width(width), m_height(height)
    {
    }

    ~TextRenderer()
    {
        deleteBuffers();
        deleteTexture();
    }

    void render() const;

    void initialize();

    void updateText(const std::string &text);

private:
    void bindTexture();

    void initializeBuffers(std::vector<GLfloat> *glPoints, std::vector<GLuint> *indices,
                           std::vector<GLfloat> *texCoords);

    void buildTextGeometry(std::vector<GLfloat> &glPoints, std::vector<GLuint> &indices,
                           std::vector<GLfloat> &texCoords) const;

    void deleteBuffers();

    void deleteTexture();

private:
    std::string m_text;
    uint32_t m_maxLength{128};

    GLuint m_vao{0};
    std::vector<GLuint> m_buffers;
    GLuint m_N{0};
    cv::Mat m_image;
    GLuint m_texture{0};

    int m_width{64};
    int m_height{64};
};

class GLideCompute
{
public:
    GLideCompute()
    {
    };

    GLideCompute(GLideSettings *gpuEngineSettings) : m_GLideSettings(gpuEngineSettings)
    {
    };

    bool initialize();

    bool setShaders(const std::map<std::string, std::shared_ptr<Shader> > &shaders);

    bool buildPyramid(cv::Mat &image);

    bool preCompute(const std::vector<glm::vec4> &mapPoints, const cv::Mat &pose);

    bool track(uint32_t frameID, cv::Mat &pose, float &outChi2, int &outN);

    bool copyDisplayTexture();

    bool writeDisplayTexture();

    bool writeDisplayTextureAndPatches(uint32_t mode);

    bool dispatchDisplayTexture(uint32_t mode);

    bool signalDisplayBackReady();

    bool getTrackResult(uint32_t frameID, cv::Mat &pose, float &chi2, int &nMeasurements);

    bool shutDown();

    void performReset();

    bool isDisplayBackReady();

    void swapDisplayBuffers();

    GLuint getDisplayTexture() { return m_displayTextureFront; }
    GLuint getDisplayPatch() { return m_ssbo_PatchVizFront; }
    bool isRenderReady() const { return m_renderReady; }

private:
    void clearTrackReduction(const int Level);

    void clearPreComputeReduction(const int Level);

    bool initializeDisplayTextures();

    bool initializeUndistort(const cv::Mat &K, const cv::Mat &dist);

    bool initializeImagePyramids();

    bool initializePreCompute();

    bool initializeTrack();

    bool readSSBO(GLuint ssbo, void *destination, size_t numBytes);

    bool rebuildH(Eigen::Matrix<float, 6, 6> &H, const float *hTemp);

    cv::Matx44f se3exp(const cv::Matx<float, 6, 1> &xi);

public:
    bool m_gpuBusy{false};

private:
    bool m_render{false};
    bool m_render2D{false};

    //TODO: organize/group member variables according to shader stage
    size_t m_maxPoints{1024};
    int m_frameWidth{0};
    int m_frameHeight{0};
    int m_nLevels{0};
    int m_patchSize{0};
    float m_maxDisplayMSE{0.0f};
    uint32_t m_nPoints{0};
    uint32_t m_maxIterations{5};
    std::vector<uint32_t> m_maxIterationsPerLevel;
    int m_patchArea{0};
    float m_patchCenter{0.0f};
    uint32_t m_enableAlign{0};
    int m_searchRadius{3};
    float m_huberK{0.08f};
    std::vector<float> m_searchThreshold{0.012f, 0.018f, 0.025f, 0.035f, 0.035f, 0.035f, 0.035f, 0.035f};
    std::vector<float> m_rejectThreshold{0.025f, 0.035f, 0.050f, 0.070f, 0.090f, 0.110f, 0.110f, 0.110f};
    std::vector<float> m_maxShift{1.5f, 2.0f, 2.5f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f};
    float m_epsNorm{0.0f};
    uint32_t m_minPoints{0};
    bool m_useUndistort{false};
    int m_useGradFilter{1};
    float m_gradEnergyMin{1e-5f};
    int m_maxDivergenceCount{2};
    //TODO: Should be set dynamically (based on min n of points, patch area)
    uint32_t m_minMeasurements{16 * 3};


    float m_scaleFactor{1.0f};
    std::vector<float> m_invScaleFactors;
    float m_fx{0.0f};
    float m_fy{0.0f};
    float m_cx{0.0f};
    float m_cy{0.0f};

    float m_k1{0.0f};
    float m_k2{0.0f};
    float m_p1{0.0f};
    float m_p2{0.0f};
    float m_k3{0.0f};

    //fence for front/back display buffers
    bool m_renderReady{false};
    GLsync m_displayFence{0};
    bool m_backReady{false};
    GLuint m_displayTextureFront{0};
    GLuint m_displayTextureBack{0};

    //used for visualizaton/rendering
    struct PatchViz
    {
        glm::vec4 patchData;
    };

    GLuint m_ssbo_PatchVizFront = 0;
    GLuint m_ssbo_PatchVizBack = 0;

    GLuint m_displayCopyTexShader{0};
    GLuint m_displayPatchesShader{0};
    GLint m_uInputTexDisplay{-1};
    //preCompute shader uniform locations
    GLint m_uPatchSizeDisplay{-1};
    GLint m_uNpointsDisplay{-1};
    GLint m_uDisplayMode{-1};
    GLint m_uMaxMSEDisplay{-1};


    GLideSettings *m_GLideSettings{nullptr};

    struct TrackResult
    {
        uint32_t frameID{0};
        cv::Mat pose;
        float chi2{0.0f};
        int N{0};
        bool success{false};
        bool ready{false};
        std::mutex mutex;
        std::condition_variable resultReady;
    } m_gpuTrackResult;

private:
    std::vector<GLuint> m_pyrTexHandles;
    std::vector<GLuint> m_tempTexHandles;
    std::vector<GLuint> m_blurTexHandles;

    std::vector<int> m_levelWidth;
    std::vector<int> m_levelHeight;

    std::vector<float> m_gaussWeights;
    float m_gaussSigma{1.0f};


    //pyramid shader handles
    GLuint m_convert8UCTo32FShader{0};
    GLuint m_pyrGauss32FShader{0};
    GLuint m_pyrResizeShader{0};

    //pyramid shader uniform locations
    GLint m_uUseUndistort{-1};
    GLint m_uUndistMapSampler{-1};
    GLint m_uBlurDirPyramid{-1};
    GLint m_uScaleFactorPyramid{-1};
    GLint m_uInputTexPyramid{-1};

    //preCompute workgroup size
    GLuint m_precomputeWGSize{64};
    GLuint m_precomputeNWG{4};

    //preCompute shader handles
    GLuint m_preComputeShader{0};
    GLuint m_preComputeRedH1Shader{0};
    GLuint m_preComputeRedH2Shader{0};

    //preCompute shader uniform locations
    GLint m_uEnableGradFilter{-1};
    GLint m_uGradEnergyMin{-1};
    GLint m_uPosePreCompute{-1};
    GLint m_uKPreCompute{-1};
    GLint m_uPatchSizePreCompute{-1};
    GLint m_uLevelPreCompute{-1};
    GLint m_uRefTexPreCompute{-1};
    GLint m_uNPointsPreCompute{-1};
    GLint m_uNGroupsReduce1PreCompute{-1};
    GLint m_uInvTexSizePrecompute{-1};
    GLint m_uReduce2PreCompute{-1};


    //preCompute cache/data that is stored per level
    struct PreComputeCache
    {
        GLuint ssbo_isValid = 0; // uint[N]
        GLuint ssbo_I = 0; // float[N * patch area]
        GLuint ssbo_J0 = 0; // vec4[N * patch area]
        GLuint ssbo_J1 = 0; // vec3[N * patch area]
        GLuint ssbo_H = 0; // float[WG Size * 21] upper-triangle

        //reduction buffers
        GLuint ssbo_HLevel = 0; // float[21]
    };

    std::vector<PreComputeCache> m_preComputeCache;


    //preCompute workgroup size
    GLuint m_trackWGSize{64};
    GLuint m_trackNWG{4};

    //track shader handles
    GLuint m_trackIter0Shader{0};
    GLuint m_trackIterAllShader{0};
    GLuint m_trackRedShader{0};
    GLuint m_trackSolveShader{0};
    GLuint m_trackStatusShader{0};

    //track uniform locations
    GLint m_uEnableAlignTrack{-1};
    GLint m_uIterationTrack{-1};

    GLint m_uKTrack{-1};
    GLint m_uPatchSizeTrack{-1};
    GLint m_uLevelTrack{-1};
    GLint m_uNpointsTrack{-1};
    GLint m_uSearchRadiusTrack{-1};
    GLint m_uSearchThresholdTrack{-1};
    GLint m_uRejectThresholdTrack{-1};
    GLint m_uMaxShiftTrack{-1};
    GLint m_uHumberKTrack{-1};
    GLint m_uNewTexTrack{-1};
    GLint m_uWritePointStatus{-1};
    GLint m_uInvTexSizeTrack{-1};


    GLint m_uKTrackIter0{-1};
    GLint m_uPatchSizeTrackIter0{-1};
    GLint m_uNLevelsTrackIter0{-1};
    GLint m_uLevelTrackIter0{-1};
    GLint m_uNpointsTrackIter0{-1};
    GLint m_uSearchRadiusTrackIter0{-1};
    GLint m_uSearchThresholdTrackIter0{-1};
    GLint m_uRejectThresholdTrackIter0{-1};
    GLint m_uMaxShiftTrackIter0{-1};
    GLint m_uHumberKTrackIter0{-1};
    GLint m_uNewTexTrackIter0{-1};
    GLint m_uWritePointStatusTrackIter0{-1};
    GLint m_uInvTexSizeTrackIter0{-1};

    GLint m_uKTrackIterAll{-1};
    GLint m_uPatchSizeTrackIterAll{-1};
    GLint m_uNpointsTrackIterAll{-1};
    GLint m_uHuberKTrackIterAll{-1};
    GLint m_uNewTexTrackIterAll{-1};
    GLint m_uWritePointStatusTrackIterAll{-1};
    GLint m_uInvTexSizeTrackIterAll{-1};


    //track reduce uniform locations
    GLint m_uNGroupsReduce1Track{-1};

    //track solve uniform locations
    GLint m_uPatchSizeSolveTrack{-1};
    GLint m_uIterationSolveTrack{-1};
    GLint m_uMinMeasurementsSolveTrack{-1};
    GLint m_uEpsNormSolveTrack{-1};
    GLint m_uIsLastIterationSolveTrack{-1};
    GLint m_uMaxDivCountSolveTrack{-1};

    //track status uniform locations
    GLint m_uPatchSizeStatusTrack{-1};
    GLint m_uNpointsStatusTrack{-1};
    GLint m_uHuberKTStatusTrack{-1};
    GLint m_uRejectThresholdStatusTrack{-1};
    GLint m_uInvTexSizeStatusTrack{-1};
    GLint m_uKStatusTrack{-1};
    GLint m_uNewTexStatusTrack{-1};

    //track shader storage buffer objects
    GLuint m_ssbo_PoseTrack = 0;


    //track cache/data that is stored per level
    struct TrackCache
    {
        GLuint ssbo_Partial = 0; // (b0,b1,b2,b3) and (b4,b5,validCount,chi2)
        GLuint ssbo_PointStatus = 0; // struct { float chi2; float valid; float u, float v}[N]
        GLuint ssbo_Align = 0;
        GLuint ssbo_State = 0;

        // Reduction buffers
        GLuint ssbo_PartialLevel = 0; // struct { vec4 b0; vec4 b1; }[1]
        //GLuint ssbo_PointStatusLevel  = 0; // reduced point status buffer [1]
    };

    std::vector<TrackCache> m_trackCache_ssbo;

    //track state data block set as 16 byte alignment:
    //64 + 16 + 20 = 100 bytes.
    //for 7 blocks of 16 bytes, pad with 3 x 4 bytes
    struct alignas(16) TrackStateBlock
    {
        glm::mat4 bestPose{glm::mat4(1.0f)}; // 64 bytes
        float bestChi{std::numeric_limits<float>::max()}; //--> 4 bytes start
        float levelStartChi{0.0f}; // --> 8
        float lastChi{0.0f}; // -- 12
        float lastDeltaNorm{0.0f}; // --> 16 bytes total end
        uint32_t divergeCount{0u}; // --> 4 bytes start
        uint32_t stop{0u}; // --> 8
        uint32_t hadValid{0u}; // --> 12
        uint32_t bestValidPts{0u}; // --> 16
        uint32_t failed{0u}; // --> 20
        uint32_t anyAccepted{0u}; // --> 24 (offset 100 bytes)
        uint32_t _pad1{0u}; // --> pad with 4 bytes
        uint32_t _pad2{0u}; // --> pad with 4 bytes
    } m_trackStateData;


    struct alignas(16) TrackPoseStateBlock
    {
        glm::mat4 pose{glm::mat4(1.0f)};
        uint32_t state{0u};
        uint32_t _pad1{0u}; // --> pad with 4 bytes
        uint32_t _pad2{0u}; // --> pad with 4 bytes
        uint32_t _pad3{0u}; // --> pad with 4 bytes
    } m_trackPoseStateData;

    //trackShader SSBO binding layout
    // Inputs:
    static const GLuint TRACK_IN_MAPPOINTS{0}; // m_ssboMapPoints (vec4 pos[])
    static const GLuint TRACK_IN_VALID{1}; // preComputeCache[L].ssbo_isValid (uint[])
    static const GLuint TRACK_IN_I{2}; // preComputeCache[L].ssbo_I (float[])
    static const GLuint TRACK_IN_J0{3}; // preComputeCache[L].ssbo_J (float[])
    static const GLuint TRACK_IN_J1{4}; // preComputeCache[L].ssbo_J (float[])

    // Outputs:
    static const GLuint TRACK_OUT_PARTIAL{5}; // trackCache[L].ssbo_Partial (  vec4 b[2*WG Size]; )
    //static const GLuint TRACK_OUT_POINT_STATUS      {5}; // trackCache[L].ssbo_Chi2Valid (vec4 {u,v,valid,chi2} per point

    // Input/Output:
    static const GLuint TRACK_INOUT_ALIGN{6}; // trackCache[L].ssbo_Align (vec4[])
    static const GLuint TRACK_INOUT_POSE{7}; // ssbo_PoseState (mat4, uint state, 3x uint padding)

    //reduceTrackShader binding layout
    // Inputs:
    static const GLuint REDUCE_IN_PARTIAL{5};
    static const GLuint REDUCE_IN_POSE{7};
    static const GLuint REDUCE_OUT_PARTIAL{6};


    //solveTrackShader shader binding layout
    static const GLuint SOLVE_IN_BLEVEL{6}; // vec4[2] (matches REDUCE_OUT_B)
    static const GLuint SOLVE_IN_HLEVEL{3}; // float[21] (packed symmetric)
    static const GLuint SOLVE_INOUT_STATE{2}; // TrackState (bestChi, divergeCount, bestPose, etc.)
    static const GLuint SOLVE_INOUT_ACCEPTED{1}; // write only to level 0 of state buffer
    static const GLuint SOLVE_INOUT_POSE{7}; // mat4 (pose)


    static const GLuint STATUS_IN_MAPPOINTS{0}; // m_ssboMapPoints (vec4 pos[])
    static const GLuint STATUS_IN_VALID{1}; // preComputeCache[L].ssbo_isValid (uint[])
    static const GLuint STATUS_IN_I{2}; // preComputeCache[L].ssbo_I (float[])
    static const GLuint STATUS_OUT_POINT_STATUS{5}; // trackCache[L].ssbo_Chi2Valid (vec4 {u,v,valid,chi2} per point
    static const GLuint STATUS_IN_POSE{7}; // ssbo_PoseState (mat4, uint state, 3x uint padding)


    GLuint m_ssboMapPoints{0};
    glm::mat4 m_poseInitial{glm::mat4(1.0f)};


    GLuint m_undistortMapTexture{0};
    GLuint m_sourceTextureR8{0};
    GLint m_copyWidthUniform{-1};
    GLuint m_readbackSSBO{0};
};


//%%%%%%%%%%%%%%%%%%%%%%%%%%%


class GLideEngine
{
public:
    //TODO: separeate methods into private/public
    GLideEngine(ORB_SLAM2::System *system,
                GLideSettings *GLidESettings,
                RunTimeStats *runTimeStats)
        : m_system(system),
          m_GPUEngineSettings(GLidESettings),
          m_runTimeStats(runTimeStats)
    {
    };

    bool initialize();

    void run();

    void stop();

    void exit();

    void updateFrames2D();

    void updateFrames3D();

    void updateMapPoints();

    void updateKFrames();

    void updateTweenIndirectFrames();

    void updateTweenDirectFrames();

    void updatePredictionFrames();

    void updateSmoothCamera(glm::mat4 &currentPose, const uint32_t frameID);

    void updateIndirectFeatureMatches(const cv::Mat &image, const std::vector<cv::KeyPoint> &kpts1,
                                      const std::vector<cv::KeyPoint> &kpts2, const std::vector<float> &d);

    void setMap(ORB_SLAM2::Map *map) { m_map = map; }

    void setViewMatrix(const glm::mat4 view) { m_vMatrix = view; }
    void setProjectionMatrix(const glm::mat4 proj) { m_pMatrix = proj; }
    void setModelMatrix(const glm::mat4 model) { m_mMatrix = model; }

    void setSquareUpdateFlag(const char &state);

    void render();

    void renderGrid();

    void renderFrames2D();

    void renderMap3D();

    void renderText();

    bool setActiveCamera(std::shared_ptr<Camera> camera);

    void setMatrices();

    void setScaleFactor(const float scale) { m_scaleFactor = scale; }

    void updateOnlyImageFrame(uint32_t frameID, const cv::Mat &image);

    void updateNewFrame(uint32_t frameID, const cv::Mat &image, const cv::Mat &pose);

    void updateRefFrame(uint32_t frameID, const cv::Mat &image, std::vector<glm::vec4> mapPoints, const cv::Mat &pose);

    bool getTrackResult(uint32_t frameID, cv::Mat &pose, float &chi2, int &N);

    void requestReset();

    void performReset();

    void clearPreTrackingDisplay(){m_preTrackDisplayOnly.store(false);}

private:
    void initTimerQueryExtension();

    void updateDirectTracking();

    void updatePreScreen();

    bool initializeWindows();

    bool initializeCompute();

    void initializeProjectionMatrix();

    bool initializeShaders();

    void initializeBuffers();

    void initializeMapPoints();

    void initializeCamera();

    void convertCVPose2CG(const cv::Mat &cvPose, glm::mat4 &cgPose) const;

    void printVersions();

    void PollEvents();

    void shutdown();

    //events
    void onEvent(const UIEvent &e) { m_uiEventManager.post(e); }

    void onMouse(const UIEvent &e);

    void onKeyboard(const UIEvent &e);

    void onWindow(const UIEvent &e);

    void setEventCallback(std::function<void(const UIEvent &)> callback) { m_windowData.callback = callback; }

    void ensureWindowContext(EGLDisplay display, EGLSurface surface, EGLContext context);

    bool getDeltaColor(glm::vec3 &c, const ColorPallete &pallete, float t);

    //for debugging
    bool dumpGPUTimings(const std::string &text);

private:
    ORB_SLAM2::System *m_system{nullptr};

    std::atomic<bool> m_preTrackDisplayOnly{true};
    bool m_render{false};
    bool m_render2D{false};
    bool m_renderGrid{false};
    bool m_renderFireyFrames{true};

    //Window
    GuiWindow *m_windowMain{nullptr};
    GuiWindow *m_windowMap3D{nullptr};

    //Viewer visuals
    int m_mainWindowWidth{640};
    int m_mainWindowHeight{480};

    int m_sideWindowWidth{640};
    int m_sideWindowheight{480};

    std::string m_windowFramesTitle{"No title"};
    std::string m_windowMapTitle{"No title"};

    float m_scaleFactor{1.0f};
    float m_fov{90.0f};
    float m_far{1000.0f};
    float m_near{1.0f};
    float m_featuresMaxDepth{10.0f};
    glm::mat4 m_p;
    glm::mat4 m_k;

    float m_gridHeight{0.0f};
    float m_gridMainSize{10.0f};
    float m_gridSecSize{0.0f};

    glm::vec3 m_bgColor{glm::vec3(0.0f)};
    glm::vec3 m_currentKeyFrameColor{glm::vec3(0.0f)};
    glm::vec3 m_AllKeyFrameColor{glm::vec3(0.0f)};
    glm::vec3 m_tweenFrameDirectColor{glm::vec3(0.0f)};
    glm::vec3 m_tweenFrameColor{glm::vec3(0.0f)};
    glm::vec3 m_mapPointsColor{glm::vec3(0.0f)};
    glm::vec3 m_mapPointsRefColor{glm::vec3(0.0f)};
    glm::vec3 m_featureLinesColor{glm::vec3(0.0f)};
    glm::vec3 m_gridMainColor{glm::vec3(0.0f)};
    glm::vec3 m_gridSecColor{glm::vec3(0.0f)};

    EGLDisplay m_eglDisplay{EGL_NO_DISPLAY};
    EGLConfig m_eglConfig{};
    EGLContext m_eglContext{EGL_NO_CONTEXT};
    EGLSurface m_eglSurface{EGL_NO_SURFACE};

    ORB_SLAM2::Map *m_map{nullptr};

    //updates from other threads
    //use use number instead of bool since different methods/asynchronous update
    uint32_t ma_LastMapPointUpdateNumber{0};
    uint32_t ma_LastFramesUpdateNumber{0};

    //tracking window graphic elements (2D)
    std::vector<glm::vec3> m_matchedFeature2DLines;
    cv::Mat m_canvasImage;
    Lines2D *m_trackLinesGfx{nullptr};

    std::vector<glm::vec3> m_directCorner2DPoints;
    std::vector<glm::vec3> m_directHighGrad2DPoints;

    //mapping window graphic elements
    //camera frames
    FrameGizmo *m_currentKeyFrameGfx{nullptr};
    glm::mat4 m_previousPose{glm::mat4(1.0f)};
    uint32_t m_lastFrameNumber{0};

    std::map<uint32_t, FrameGizmo *> m_keyFramesGfx;
    std::map<uint32_t, FrameGizmo *> m_tweenFramesDirectGfx;
    std::map<uint32_t, FrameGizmo *> m_tweenFramesGfx;
    int m_maxTweenFrames{80000};

    //point clouds
    PointCloud *m_mapPointsGfx{nullptr};
    PointCloud *m_mapPointsRefGfx{nullptr};

    //canvas
    Canvas *m_canvasSideWindow{nullptr};
    Canvas *m_canvasGrid{nullptr};

    UIEventManager m_uiEventManager;

    std::map<std::string, std::shared_ptr<Shader> > m_shaders;
    std::shared_ptr<Camera> m_activeCamera{nullptr};

    GLuint renderFBO{0};
    GLuint depthFBO{0};

    glm::mat4 m_mMatrix{glm::mat4(1.0f)};
    glm::mat4 m_vMatrix{glm::mat4(1.0f)};
    glm::mat4 m_pMatrix{glm::mat4(1.0f)};
    glm::mat4 m_mvpMatrix{glm::mat4(1.0f)};

    GLideSettings *m_GPUEngineSettings{nullptr};
    RunTimeStats *m_runTimeStats{nullptr};

    std::mutex m_stateMutex;
    std::atomic<bool> m_stop{false};

    GuiWindow::WindowData m_windowData{};

    //timing variables (delta time, FPS)
    float m_oldTime{0.0f};
    float m_newTime{0.0f};
    float m_dt{0.0f};
    std::deque<float> m_frameTimes;
    const uint32_t m_N = 100;


    //pause non-rendering stuff
    std::atomic<bool> m_pauseSimulation{false};

    bool m_isInitialized{false};
    std::mutex m_directTrackingMutex;
    cv::Mat m_sourceImage;
    uint32_t m_sourceFrameID{0};
    bool m_directTrackDataAvailable{false};
    std::condition_variable m_newFrameReady;


    //in GLSL SSBO (std430) alignment uses 16-byte vec4
    std::vector<glm::vec4> m_slamMapPoints;
    cv::Mat m_initialPose;
    bool m_runPrecompute{false};

    //Compute module
    GLideCompute *m_gpuCompute{nullptr};


    //Reset request
    std::atomic<bool> m_resetRequested{false};

    //Timing related
    bool m_logTiming{false}; // enable log timing

    GLsync m_trackFence = 0;

    enum class GpuJobKind
    {
        Pyramid, // New
        Precompute,
        Track,
        PrecomputeCPU,
        TrackCPU
    };

    struct GpuJobInFlight
    {
        bool pending = false;
        uint32_t frameID = 0;
        GpuJobKind kind = GpuJobKind::Track;
        std::chrono::steady_clock::time_point t0;

        // NOTE: no GPU timer query anymore (EXT_disjoint_timer_query not reliable on Radxa)
        // GLuint query = 0;  <-- REMOVE
    };

    GpuJobInFlight m_gpuJob;

    struct GpuJobSample
    {
        uint32_t frameID;
        GpuJobKind kind;
        float ms;
    };

    std::vector<GpuJobSample> m_gpuJobSamples;
    float m_elapsedTime{0.0f};

    bool m_renderFireFrames{false};
    //firey frames
    ColorPallete m_colorfireyPallete;

    //text
    TextRenderer *m_textRenderer;


};


#endif //GPU_ENGINE
