-- Fibaro HC3 QuickApp (type: com.fibaro.motionSensor)
-- QuickApp variable: autoResetSec = 15

function QuickApp:onInit()
    self:debug("Xiaomi Dog Sensor - init")
    self.resetTimer = nil
    self:updateProperty("value", false)
end

function QuickApp:triggerMotion()
    local sec = tonumber(self:getVariable("autoResetSec")) or 15
    self:updateProperty("value", true)
    self:debug("Dog detected (auto-reset in " .. sec .. "s)")
    if self.resetTimer then
        clearTimeout(self.resetTimer)
    end
    self.resetTimer = setTimeout(function()
        self:updateProperty("value", false)
        self.resetTimer = nil
    end, sec * 1000)
end
