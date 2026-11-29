-- Fibaro HC3 QuickApp (type: com.fibaro.motionSensor)
-- QuickApp variable: autoResetSec = 50

function QuickApp:onInit()
    self:debug("Xiaomi Motion Sensor - init")
    self.resetTimer = nil
    self:updateProperty("value", false)
end

function QuickApp:triggerMotion()
    local sec = tonumber(self:getVariable("autoResetSec")) or 50
    self:updateProperty("value", true)
    self:debug("Person detected (auto-reset in " .. sec .. "s)")
    if self.resetTimer then
        clearTimeout(self.resetTimer)
    end
    self.resetTimer = setTimeout(function()
        self:updateProperty("value", false)
        self.resetTimer = nil
    end, sec * 1000)
end

function QuickApp:clearMotion()
    if self.resetTimer then
        clearTimeout(self.resetTimer)
        self.resetTimer = nil
    end
    self:updateProperty("value", false)
    self:debug("Motion cleared on exit")
end
